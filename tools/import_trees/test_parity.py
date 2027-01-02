#!/usr/bin/env python3
"""Parity of this importer with tinymind (C++)'s (apps/import_trees, from TINYMIND_DIR,
default ../tinymind), and of the generated Rust with the tinymind (C++) runtime.

For every model family (IsolationForest included, and features far from zero), both importers export the same trained model on the
same feature grid. The integer models must be identical: every tree's nodes,
thresholds and leaves, the tree classes, the base scores, the output scale and
the feature grids. Then each output is checked on its own runtime against the
shared integer reference: tinymind (C++)'s header with g++ under all three of its
evaluation policies, and the Rust module with cargo in both of its forms (pool
walk, nested ifs and packed trees), including quantize_features. Equal
references and two runtimes that each match theirs make the Rust and the C++
bit-identical. The packed trees (QTreeCompactEval's tables, which the Rust
importer packs itself) must equal the C++ build's, read from a program
compiled against each header, and from a header of synthetic trees that reach
every type choice and a node shared by two parents. Last, both quantizers round
the values where adding 0.5 in f32 is wrong: next to a half, and odd numbers
from 2^23 on.

  python3 -I -B tools/import_trees/test_parity.py

Needs numpy and scikit-learn; XGBoost and LightGBM models are checked when
those packages are installed (CI installs them), and skipped otherwise.
"""

import importlib.util
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TINYMIND_DIR = os.environ.get("TINYMIND_DIR", os.path.join(ROOT, "..", "tinymind"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CPP = load(os.path.join(TINYMIND_DIR, "apps", "import_trees", "tinymind_import_trees.py"), "tinymind_trees_cpp")
RS = load(os.path.join(HERE, "tinymind_import_trees.py"), "tinymind_trees_rs")


def data(n, features, classes, seed, integer=False):
    """Deterministic samples around zero, labels from a fixed rule."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, features))
    if integer:
        X = np.round(X * 30.0)
    score = X @ np.linspace(1.0, -0.5, features) + 0.5 * np.sin(3.0 * X[:, 0])
    if classes == 0:
        return X, score
    edges = np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1])
    return X, np.searchsorted(edges, score)


def models():
    from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
                                  GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    yield "DecisionTreeClassifier", DecisionTreeClassifier(max_depth=5, random_state=0), 3, {}
    yield "DecisionTreeRegressor", DecisionTreeRegressor(max_depth=5, random_state=0), 0, {}
    yield "RandomForestClassifier hard", RandomForestClassifier(n_estimators=12, max_depth=4, random_state=0), 3, {}
    yield "RandomForestClassifier soft", RandomForestClassifier(n_estimators=6, max_depth=3, random_state=0), 3, {"voting": "soft"}
    yield "RandomForestRegressor", RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0), 0, {}
    yield "ExtraTreesClassifier", ExtraTreesClassifier(n_estimators=10, max_depth=4, random_state=0), 4, {}
    yield "ExtraTreesRegressor", ExtraTreesRegressor(n_estimators=8, max_depth=4, random_state=0), 0, {}
    yield "GradientBoostingClassifier multiclass", GradientBoostingClassifier(n_estimators=15, max_depth=3, random_state=0), 3, {}
    yield "GradientBoostingClassifier binary", GradientBoostingClassifier(n_estimators=20, max_depth=3, random_state=0), 2, {}
    yield "GradientBoostingRegressor", GradientBoostingRegressor(n_estimators=20, max_depth=3, random_state=0), 0, {}
    try:
        import xgboost as xgb
    except ImportError:
        print("skip       XGBoost (not installed)")
    else:
        kw = dict(n_estimators=15, max_depth=3, random_state=0, n_jobs=1)
        yield "XGBClassifier multiclass", xgb.XGBClassifier(**kw), 3, {}
        yield "XGBClassifier binary", xgb.XGBClassifier(**kw), 2, {}
        yield "XGBRegressor", xgb.XGBRegressor(**kw), 0, {}
    try:
        import lightgbm as lgb
    except ImportError:
        print("skip       LightGBM (not installed)")
    else:
        kw = dict(n_estimators=15, num_leaves=8, random_state=0, n_jobs=1, verbose=-1)
        yield "LGBMClassifier multiclass", lgb.LGBMClassifier(**kw), 3, {}
        yield "LGBMClassifier binary", lgb.LGBMClassifier(**kw), 2, {}
        yield "LGBMRegressor", lgb.LGBMRegressor(**kw), 0, {}
    # Features whose range excludes 0, as most sensor data does: the grid's zero
    # point lies outside the storage range. The second also has one feature so
    # far from 0 that its grid is widened to include 0.
    yield "RandomForestClassifier offset", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=0), 3, {"offset": 50.0}
    yield "GradientBoostingRegressor far", GradientBoostingRegressor(n_estimators=10, max_depth=3, random_state=0), 0, {"offset": 1.0e6}
    # IsolationForest: an additive ensemble of path lengths (unsupervised: fit
    # ignores the labels). The second draws a feature subset per tree, which
    # the importer maps back to the input's columns, and sets the threshold
    # from a contamination rate.
    from sklearn.ensemble import IsolationForest
    yield "IsolationForest", IsolationForest(n_estimators=20, random_state=0), 0, {}
    yield "IsolationForest subsets", IsolationForest(n_estimators=12, max_features=0.6, max_samples=64,
                                                     contamination=0.1, random_state=0), 0, {}


def same_integer_model(a, b):
    """Every integer the two importers produce, compared field by field."""
    assert (a.kind, a.task, a.num_outputs) == (b.kind, b.task, b.num_outputs)
    assert (a.anomaly_threshold, a.average_path) == (b.anomaly_threshold, b.average_path)
    assert a.output_scale == b.output_scale
    assert list(a.tree_class) == list(b.tree_class)
    assert [int(v) for v in a.base] == [int(v) for v in b.base]
    assert a.quant.dtype == b.quant.dtype and a.quant.integer_valued == b.quant.integer_valued
    assert np.array_equal(a.quant.scale, b.quant.scale)
    assert np.array_equal(a.quant.zero_point, b.quant.zero_point)
    assert len(a.qtrees) == len(b.qtrees)
    for s, t in zip(a.qtrees, b.qtrees):
        for f in ("feature", "threshold", "left", "right", "leaf"):
            assert [int(v) for v in getattr(s, f)] == [int(v) for v in getattr(t, f)], f


def compact_matches(tmp, header, name, kind, qtrees, cxx_inc):
    """Our packer's tables equal tinymind (C++)'s detail::QCompactTree tables."""
    import subprocess
    src = os.path.join(tmp, name + "_compact.cpp")
    exe = os.path.join(tmp, name + "_compact")
    with open(src, "w") as fh:
        fh.write(RS.compact_dump_cpp(os.path.basename(header), name, kind, len(qtrees)))
    subprocess.run(["g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic", "-o", exe, src,
                    "-I" + os.path.dirname(header)] + ["-I" + d for d in cxx_inc], check=True)
    cpp = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
    ours = RS.compact_dump(qtrees)
    if cpp != ours:
        diff = next(i for i, (a, b) in enumerate(zip(cpp.splitlines() + [""], ours.splitlines() + [""])) if a != b)
        raise AssertionError("packed trees differ at line %d: C++ %r, ours %r"
                             % (diff + 1, (cpp.splitlines() + [""])[diff], (ours.splitlines() + [""])[diff]))


def synthetic_trees():
    """Trees the trained models do not produce, for the packer's type choices:
    a leaf root, int8 and int16 leaf bounds, int32 leaves, 128 distinct leaves
    and 128 decision nodes (u16 references), split features 255 and 256 (u8
    and u16 features), repeated leaves, and a subtree shared by two parents
    (packed twice, counted once per path)."""
    T = RS._QTree

    def tree(nodes):
        t = T()
        for f, th, l, r, v in nodes:
            t.feature.append(f)
            t.threshold.append(th)
            t.left.append(l)
            t.right.append(r)
            t.leaf.append(v)
        return t

    def leaf(v):
        return (-1, 0, -1, -1, v)

    def chain(n_internal, leaf_value, feature=0):
        """A right-leaning chain: node i splits, its left is a leaf."""
        nodes = []
        for i in range(n_internal):
            nodes.append((feature, i - 100, 2 * i + 1, 2 * i + 2, 0))
            nodes.append(leaf(leaf_value(i)))
        nodes.append(leaf(leaf_value(n_internal)))
        return tree(nodes)

    yield tree([leaf(-5)])
    yield tree([(0, 0, 1, 2, 0), leaf(-128), leaf(127)])
    yield tree([(1, -3, 1, 2, 0), leaf(-128), leaf(128)])
    yield tree([(2, 7, 1, 2, 0), leaf(-32768), leaf(32767)])
    yield tree([(3, 7, 1, 2, 0), leaf(-32769), leaf(5)])
    yield tree([(255, 1, 1, 2, 0), leaf(4), leaf(4)])
    yield tree([(256, 1, 1, 2, 0), leaf(1), leaf(2)])
    yield chain(127, lambda i: i)            # 127 nodes, 128 leaves: u16
    yield chain(126, lambda i: i % 3)        # 126 nodes, 3 leaves: u8
    yield chain(127, lambda i: i % 3)        # 127 nodes: u8
    yield chain(128, lambda i: i % 3)        # 128 nodes: u16
    # Node 3 is the right child of node 0 and of node 1.
    yield tree([(0, 0, 1, 3, 0), (1, 5, 2, 3, 0), leaf(9), (2, -5, 4, 5, 0), leaf(1), leaf(9)])


def synthetic_header(path, name, trees):
    rows = ["#pragma once\n#include <cstdint>\n#include \"qtree.hpp\"\nnamespace %s\n{\n" % name,
            "    typedef int16_t InputType;\n"]
    for k, t in enumerate(trees):
        rows.append("    struct Tree%d\n    {\n        static constexpr tinymind::QTreeNode<InputType> nodes[%d] =\n"
                    "        {\n" % (k, len(t)))
        for f, th, l, r, v in zip(t.feature, t.threshold, t.left, t.right, t.leaf):
            rows.append("            { %d, %d, %d, %d, %d },\n" % (f, th, l, r, v))
        rows.append("        };\n    };\n")
    rows.append("}\n")
    with open(path, "w") as fh:
        fh.write("".join(rows))


def rounding_matches(tmp, target, cxx_inc):
    """Both quantizers, in Python and compiled, on values where `v + 0.5` rounds."""
    from sklearn.tree import DecisionTreeRegressor
    grid = np.arange(40.0).reshape(-1, 1)
    model = DecisionTreeRegressor(max_depth=2, random_state=0).fit(grid, grid[:, 0])
    below = float(np.nextafter(np.float32(0.5), np.float32(0.0)))
    for zp, x, want in (
            (0, [below, -below, 0.5, -0.5, 1.5, -2.5, 1e30, -1e30], [0, 0, 1, -1, 2, -3, 32767, -32768]),
            (-8388609, [8388609.0, 8388611.0, 8388610.0], [0, 2, 1]),
            (8388609, [-8388609.0, -8388611.0, -8388610.0], [0, -2, -1])):
        X = np.array(x).reshape(-1, 1)
        for tool, ext, kw in ((CPP, "hpp", {"include_dirs": cxx_inc}), (RS, "rs", {"target_dir": target})):
            quant = tool.FeatureQuant(np.array([1.0], np.float32), np.array([zp]), "int16")
            got = [int(v) for v in quant.quantize(X)[:, 0]]
            assert got == want, "%s: %s, not %s" % (tool.__name__, got, want)
            exported = tool.export_trees(model, grid, os.path.join(tmp, "edges." + ext), "edges", quant=quant)
            exported.verify(X, **kw)
    for tool in (CPP, RS):
        quant = tool.FeatureQuant(np.array([1.0], np.float32), np.array([3]), "int16")
        got = [int(v) for v in quant.quantize(np.array([[np.nan], [np.inf], [-np.inf]]))[:, 0]]
        assert got == [3, 32767, -32768], "%s: %s" % (tool.__name__, got)


def library_predictions(tmp):
    """Each module's output against the library's own predict(), which the C++ importer shares no
    code with: objectives that apply a function to the sum of the trees, early stopping, several
    trees per round and class, and models that have to be refused. Returns the failures."""
    import contextlib
    import io

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    s = X @ np.array([1.0, 0.5, -0.5, 0.2])
    positive, share, binary, three = np.exp(s / 2), 1 / (1 + np.exp(-s)), (s > 0).astype(int), np.digitize(s, [-0.5, 0.5])
    category = X.copy()
    category[:, 0] = rng.integers(0, 6, len(X))
    later = [(X, -s)]   # a set to stop on that gets worse from the first rounds on
    failures, cases = 0, []
    try:
        import xgboost as xgb
    except ImportError:
        xgb = None
    else:
        kw = dict(n_estimators=8, max_depth=3, random_state=0, n_jobs=1)
        for objective, y, link in (("count:poisson", np.round(positive), "exp"), ("reg:gamma", positive, "exp"),
                                   ("reg:tweedie", positive, "exp"), ("reg:logistic", share, "sigmoid"),
                                   ("reg:absoluteerror", s, "identity")):
            cases.append(("XGBRegressor " + objective, xgb.XGBRegressor(objective=objective, **kw), y, link, {}))
        cases += [
            ("XGBRegressor early stopping", xgb.XGBRegressor(early_stopping_rounds=5, **{**kw, "n_estimators": 60}), s,
             "identity", dict(eval_set=later, verbose=False)),
            ("XGBClassifier parallel trees", xgb.XGBClassifier(num_parallel_tree=3, **kw), three, "identity", {}),
            ("XGBRFClassifier", xgb.XGBRFClassifier(n_estimators=5, max_depth=3, random_state=0), three, "identity", {}),
            ("XGBClassifier binary:logitraw", xgb.XGBClassifier(objective="binary:logitraw", **kw), binary,
             "refused: XGBClassifier: predict() does not give", {}),
            ("XGBRegressor dart", xgb.XGBRegressor(booster="dart", rate_drop=0.5, **kw), s, "refused: only XGBoost gbtree", {}),
            ("XGBRegressor categorical", xgb.XGBRegressor(enable_categorical=True, feature_types=["c", "q", "q", "q"],
                                                          tree_method="hist", **kw), s, "refused: XGBoost categorical", {}),
            ("Booster count:poisson", lambda: xgb.train({"objective": "count:poisson"},
                                                        xgb.DMatrix(X, np.round(positive)), 8), None, "exp", {}),
            ("Booster with named features", lambda: xgb.train(
                {"objective": "count:poisson"}, xgb.DMatrix(X, np.round(positive), feature_names=list("abcd")), 8),
             None, "exp", {})]
    try:
        import lightgbm as lgb
    except ImportError:
        lgb = None
    else:
        kw = dict(n_estimators=8, num_leaves=8, random_state=0, n_jobs=1, verbose=-1)
        cases += [
            ("LGBMRegressor poisson", lgb.LGBMRegressor(objective="poisson", **kw), np.round(positive), "exp", {}),
            ("LGBMRegressor cross_entropy", lgb.LGBMRegressor(objective="cross_entropy", **kw), share, "sigmoid", {}),
            ("LGBMRegressor reg_sqrt", lgb.LGBMRegressor(reg_sqrt=True, **kw), s, "signed square", {}),
            ("LGBMRegressor early stopping", lgb.LGBMRegressor(**{**kw, "n_estimators": 60}), s, "identity",
             dict(eval_set=later, callbacks=[lgb.early_stopping(3, verbose=False)])),
            ("LGBMRegressor cross_entropy_lambda", lgb.LGBMRegressor(objective="cross_entropy_lambda", **kw), share,
             "refused: LGBMRegressor: predict() is not", {}),
            ("LGBMRegressor zero_as_missing", lgb.LGBMRegressor(zero_as_missing=True, **kw), s,
             "refused: LightGBM zero_as_missing", {})]
    for name, model, y, expected, fit in cases:
        x = category if name.endswith("categorical") else X
        try:
            with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
                if callable(model) and y is None:
                    model = model()
                    predict = lambda v: model.predict(xgb.DMatrix(v, feature_names=model.feature_names))
                else:
                    model.fit(x, y, **fit)
                    predict = model.predict
                export = RS.export_trees(model, x, os.path.join(tmp, "library.rs"), "library",
                                         quant=RS.FeatureQuant.from_data(x, "int16"))
            got = export.link
            ours, theirs = export.predict(x), np.asarray(predict(x), dtype=np.float64)
            # An int16 grid moves a sample over a split now and then; most are exact.
            exact = np.mean(np.abs(ours - theirs) <= 1e-4 * np.maximum(1.0, np.abs(theirs)))
            if exact < 0.97:
                got = "%s, but %.0f%% of the outputs differ from predict()" % (got, 100 * (1 - exact))
            elif got != "identity" and RS._prediction(got) not in open(export.path).read():
                got += ", which the module does not say"
        except ValueError as e:
            got = "refused: %s" % e
        ok = got.startswith(expected) if expected.startswith("refused") else got == expected
        failures += not ok
        print("predict()  %-40s %s" % (name, expected if ok else "WRONG: %s, not %s" % (got, expected)))
    if cases:
        print("predict()  %d models, %d wrong" % (len(cases), failures))
    return failures


def main():
    failures = 0
    cases = 0
    cxx_inc = [os.path.join(TINYMIND_DIR, d) for d in ("cpp", os.path.join("cpp", "include"), "include")]
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "target")
        for k, (name, model, classes, kw) in enumerate(models()):
            # Calibrated grids in each type, and integer features, by turns.
            dtype = ("int8", "uint8", "int16", "integer")[k % 4]
            kw = dict(kw)
            offset = kw.pop("offset", 0.0)
            if offset:
                dtype = "int8"
            X, y = data(240, 5, classes, seed=k, integer=(dtype == "integer"))
            if offset == 1.0e6:
                X[:, 0] = offset + X[:, 0] * 1.0e-4   # tiny span, far from 0
                X[:, 1:] += 50.0
            elif offset:
                X += offset
            model.fit(X, y)
            quant = (RS.FeatureQuant.integer(5, "int16") if dtype == "integer"
                     else RS.FeatureQuant.from_data(X, dtype))
            cquant = CPP.FeatureQuant(quant.scale, quant.zero_point, quant.dtype, quant.integer_valued)
            try:
                c = CPP.export_trees(model, X, os.path.join(tmp, "m%d.hpp" % k), "m%d" % k, quant=cquant, **kw)
                r = RS.export_trees(model, X, os.path.join(tmp, "m%d.rs" % k), "m%d" % k, quant=quant, **kw)
                same_integer_model(c, r)
                assert np.array_equal(c.predict_raw(X), r.predict_raw(X))
                c.verify(X, include_dirs=cxx_inc)
                r.verify(X, target_dir=target)
                compact_matches(tmp, os.path.join(tmp, "m%d.hpp" % k), "m%d" % k, c.kind, r.qtrees, cxx_inc)
                cases += 1
                print("case       %-40s %-7s %3d trees  IDENTICAL" % (name, dtype, len(r.qtrees)))
            except Exception as e:  # report every case, then fail
                failures += 1
                print("case       %-40s %-7s DIFFERENT: %s" % (name, dtype, e))
        trees = list(synthetic_trees())
        header = os.path.join(tmp, "synthetic.hpp")
        synthetic_header(header, "synthetic", trees)
        try:
            compact_matches(tmp, header, "synthetic", "vote", trees, cxx_inc)
            types = sorted({(c.ref_type, c.feature_type, c.leaf_type) for c in map(RS._compact, trees)})
            print("case       %-40s %3d trees  IDENTICAL (%s)"
                  % ("synthetic packed trees", len(trees), ", ".join("/".join(t) for t in types)))
            cases += 1
        except Exception as e:
            failures += 1
            print("case       %-40s DIFFERENT: %s" % ("synthetic packed trees", e))
        try:
            rounding_matches(tmp, target, cxx_inc)
            print("rounding of the feature quantizers               IDENTICAL")
        except Exception as e:
            failures += 1
            print("rounding of the feature quantizers               DIFFERENT: %s" % e)
        wrong = library_predictions(tmp)
    print("%d models identical, %d different" % (cases, failures))
    return 1 if failures or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
