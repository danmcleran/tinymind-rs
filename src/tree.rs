//! Quantized decision trees and gradient-boosted tree ensembles (C++
//! `cpp/qtree.hpp`).
//!
//! A tree walk is a handful of integer compares and branches: no
//! multiply-accumulates, no activation tables. Each split compares one input
//! feature against a threshold on the same integer grid as the feature. An affine
//! map is monotone, so `x_q <= t_q` makes the same decision as `x <= t` in the
//! real domain, except for an input within one grid step of the threshold. Leaf
//! values are `i32`, so an ensemble can add them up into per-class scores.
//!
//! - [`QTreeNode`]: one node of a flat node array (a *pool*), with integer
//!   indices to its children.
//! - [`QDecisionTree`]: one tree, rooted at node 0; returns its leaf's value.
//! - [`QGbdt`]: an additive ensemble whose trees share one pool. Each tree adds
//!   its leaf value to one class's score; the prediction is the class with the
//!   largest score. A single regression output is the case of one class.
//!
//! Both borrow their arrays, so a model can be `static` or `const` data in
//! flash, and both are generic over the threshold type `T` and the input type
//! `I` (`i8`, `u8`, `i16`, anything that converts losslessly to `i32`); the
//! compare is made in `i32`, as in the C++.
//!
//! # Malformed models
//!
//! The C++ reads out of bounds for a child, root or feature index outside the
//! model (undefined behaviour), and checks indices at compile time only for its
//! compile-time models. Here every function is total instead: a walk that meets
//! an index outside the pool or the input stops and contributes 0, and a tree
//! whose class index is out of range contributes nothing. A cyclic pool ends
//! after as many steps as the pool has nodes, as in the C++. Well-formed models
//! give the C++ results exactly; check a model with [`QDecisionTree::is_valid`]
//! or [`QGbdt::is_valid`], which are `const fn`, so a model in a `const` can be
//! checked at compile time:
//!
//! ```
//! use tinymind::tree::{QDecisionTree, QTreeNode};
//!
//! const fn split(feature: i16, threshold: i8, left: i16, right: i16) -> QTreeNode<i8> {
//!     QTreeNode { feature, threshold, left, right, leaf_value: 0 }
//! }
//! const fn leaf(value: i32) -> QTreeNode<i8> {
//!     QTreeNode { feature: -1, threshold: 0, left: -1, right: -1, leaf_value: value }
//! }
//!
//! // x[0] <= 10 ? 1 : (x[1] <= -5 ? 2 : 3)
//! static NODES: [QTreeNode<i8>; 5] = [split(0, 10, 1, 2), leaf(1), split(1, -5, 3, 4), leaf(2), leaf(3)];
//! const TREE: QDecisionTree<'static, i8, 5, 2> = QDecisionTree::new(&NODES);
//! const _: () = assert!(TREE.is_valid());
//!
//! assert_eq!(TREE.predict(&[10i8, 0]), 1);
//! assert_eq!(TREE.predict(&[11i8, -5]), 2);
//! assert_eq!(TREE.predict(&[11i8, -4]), 3);
//! ```
//!
//! - [`QCompactTree`]: one tree in the packed form of the C++
//!   `QTreeCompactEval` policy: decision nodes only, in pre-order, and each
//!   distinct leaf value once, in the narrowest types that hold them (4 bytes a
//!   node for small trees with `i8` thresholds).
//!
//! # Compile-time models
//!
//! The C++ compile-time models (`QStaticDecisionTree`, `QStaticGBDT`) run a
//! pool through the type system under one of three evaluation policies; Rust
//! cannot compute a table's types from a pool that way, so those types are not
//! ported. The repository's tree importer (`tools/import_trees`, for
//! scikit-learn, XGBoost and LightGBM models) writes all three policies into
//! the module instead: the pool walked by these types (`QTreeWalkEval`), the
//! trees as nested `if`s (`QTreeInlineEval`), and each tree packed into a
//! [`QCompactTree`] the way `QTreeCompactEval` packs it at compile time.

/// One node of a quantized decision tree (C++ `QTreeNode`).
///
/// `feature >= 0` marks a split: go to `left` if `x[feature] <= threshold`,
/// else to `right` (indices into the same node array). `feature < 0` marks a
/// leaf, whose prediction is `leaf_value`; a split's `leaf_value` and a leaf's
/// other fields are not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QTreeNode<T> {
    /// Input feature this node splits on; negative for a leaf.
    pub feature: i16,
    /// Split threshold, on the feature's integer grid.
    pub threshold: T,
    /// Child for `x[feature] <= threshold`.
    pub left: i16,
    /// Child for `x[feature] > threshold`.
    pub right: i16,
    /// The leaf's value.
    pub leaf_value: i32,
}

/// The node at index `n`, or `None` outside the pool.
fn node<T>(nodes: &[QTreeNode<T>], n: i16) -> Option<&QTreeNode<T>> {
    usize::try_from(n).ok().and_then(|i| nodes.get(i))
}

/// Walk the tree rooted at `root` in the pool `nodes` to a leaf and return its
/// value (C++ `walkQTree`). At most `max_nodes` splits are followed, so a cyclic
/// pool ends; the node reached then gives its `leaf_value`, as in the C++. An
/// index outside `nodes` or `x` ends the walk with 0 (see the module docs).
pub fn walk_tree<I, T>(nodes: &[QTreeNode<T>], root: i16, x: &[I], max_nodes: usize) -> i32
where
    I: Copy + Into<i32>,
    T: Copy + Into<i32>,
{
    let mut n = root;
    for _ in 0..max_nodes {
        let Some(node) = node(nodes, n) else {
            return 0;
        };
        if node.feature < 0 {
            return node.leaf_value;
        }
        let Some(&xv) = x.get(node.feature as usize) else {
            return 0;
        };
        n = if xv.into() <= node.threshold.into() {
            node.left
        } else {
            node.right
        };
    }
    node(nodes, n).map_or(0, |node| node.leaf_value)
}

/// Whether every split in `nodes` reads a feature below `features` and points
/// at children inside the pool (C++ `qtreePoolIsValid`).
const fn pool_is_valid<T>(nodes: &[QTreeNode<T>], features: usize) -> bool {
    let len = nodes.len();
    let mut i = 0;
    while i < len {
        let n = &nodes[i];
        if n.feature >= 0
            && (n.feature as usize >= features
                || n.left < 0
                || n.left as usize >= len
                || n.right < 0
                || n.right as usize >= len)
        {
            return false;
        }
        i += 1;
    }
    true
}

/// A single quantized decision tree over `FEATURES` inputs, with `NODES` nodes;
/// `nodes[0]` is the root (C++ `QDecisionTree`).
#[derive(Clone, Copy, Debug)]
pub struct QDecisionTree<'a, T, const NODES: usize, const FEATURES: usize> {
    /// The node pool.
    pub nodes: &'a [QTreeNode<T>; NODES],
}

impl<'a, T, const NODES: usize, const FEATURES: usize> QDecisionTree<'a, T, NODES, FEATURES> {
    /// A tree over the pool `nodes`.
    pub const fn new(nodes: &'a [QTreeNode<T>; NODES]) -> Self {
        Self { nodes }
    }

    /// Whether every split reads a feature below `FEATURES` and points at
    /// children inside the pool. A cycle is not detected; it ends as described
    /// in the module docs.
    pub const fn is_valid(&self) -> bool {
        pool_is_valid(self.nodes, FEATURES)
    }

    /// The value of the leaf that `x` reaches.
    pub fn predict<I: Copy + Into<i32>>(&self, x: &[I; FEATURES]) -> i32
    where
        T: Copy + Into<i32>,
    {
        const { assert!(NODES > 0 && FEATURES > 0, "a tree needs nodes and features") };
        walk_tree(self.nodes, 0, x, NODES)
    }
}

/// A gradient-boosted ensemble of `TREES` trees sharing one pool of `NODES`
/// nodes, scoring `CLASSES` classes from `FEATURES` inputs (C++ `QGBDT`).
///
/// Tree `t` starts at `nodes[tree_root[t]]` and adds its leaf value to the
/// score of class `tree_class[t]`. Scores start at `base_score` (zero when
/// `None`).
#[derive(Clone, Copy, Debug)]
pub struct QGbdt<
    'a,
    T,
    const TREES: usize,
    const CLASSES: usize,
    const NODES: usize,
    const FEATURES: usize,
> {
    /// The shared node pool.
    pub nodes: &'a [QTreeNode<T>; NODES],
    /// Each tree's root index into `nodes`.
    pub tree_root: &'a [i16; TREES],
    /// The class each tree scores, in `0..CLASSES` (0 for a regression).
    pub tree_class: &'a [i16; TREES],
    /// Each class's starting score, or `None` for zeros.
    pub base_score: Option<&'a [i32; CLASSES]>,
}

impl<T, const TREES: usize, const CLASSES: usize, const NODES: usize, const FEATURES: usize>
    QGbdt<'_, T, TREES, CLASSES, NODES, FEATURES>
{
    /// Whether every split reads a feature below `FEATURES` and points at
    /// children inside the pool, every root is inside the pool, and every class
    /// index is below `CLASSES`. A cycle is not detected; it ends as described
    /// in the module docs.
    pub const fn is_valid(&self) -> bool {
        let mut t = 0;
        while t < TREES {
            let root = self.tree_root[t];
            let class = self.tree_class[t];
            if root < 0 || root as usize >= NODES || class < 0 || class as usize >= CLASSES {
                return false;
            }
            t += 1;
        }
        pool_is_valid(self.nodes, FEATURES)
    }

    /// Every class's score: its base score plus the leaf values of its trees,
    /// added in tree order and held at the ends of the `i32` range (the C++ leaves
    /// an overflow undefined).
    pub fn forward<I: Copy + Into<i32>>(&self, x: &[I; FEATURES]) -> [i32; CLASSES]
    where
        T: Copy + Into<i32>,
    {
        const {
            assert!(
                TREES > 0 && CLASSES > 0 && NODES > 0 && FEATURES > 0,
                "an ensemble needs trees, classes, nodes and features"
            )
        };
        let mut scores = self.base_score.copied().unwrap_or([0; CLASSES]);
        for (&root, &class) in self.tree_root.iter().zip(self.tree_class) {
            let leaf = walk_tree(self.nodes, root, x, NODES);
            if let Some(s) = usize::try_from(class).ok().and_then(|c| scores.get_mut(c)) {
                *s = s.saturating_add(leaf);
            }
        }
        scores
    }

    /// The class with the largest score; the lowest index on a tie.
    pub fn predict<I: Copy + Into<i32>>(&self, x: &[I; FEATURES]) -> usize
    where
        T: Copy + Into<i32>,
    {
        let scores = self.forward(x);
        // The running best is carried by value, not re-read by index: panic
        // freedom must not depend on the compiler proving `best` in range.
        let mut best = (0, scores.first().copied().unwrap_or(0));
        for (c, &s) in scores.iter().enumerate().skip(1) {
            if s > best.1 {
                best = (c, s);
            }
        }
        best.0
    }
}

/// A decision node of a [`QCompactTree`] (C++ `QCompactTreeNode`).
///
/// `left` and `right` are child references: a reference with the top bit of
/// `R` set ([`CompactRef::LEAF_TAG`]) indexes the leaf table, any other is the
/// index of the child's decision node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QCompactTreeNode<F, T, R> {
    /// Input feature this node splits on.
    pub feature: F,
    /// Split threshold, on the feature's integer grid.
    pub threshold: T,
    /// Child for `x[feature] <= threshold`.
    pub left: R,
    /// Child for `x[feature] > threshold`.
    pub right: R,
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
}

/// The child-reference type of a [`QCompactTree`]: `u8` for trees of up to
/// 127 decision nodes and 127 distinct leaves, else `u16` (up to 32767 each),
/// as the C++ picks it. Sealed: implemented for `u8` and `u16` only.
pub trait CompactRef: Copy + Into<usize> + sealed::Sealed {
    /// The top bit, which marks a reference to the leaf table.
    const LEAF_TAG: usize;
}

impl CompactRef for u8 {
    const LEAF_TAG: usize = 0x80;
}

impl CompactRef for u16 {
    const LEAF_TAG: usize = 0x8000;
}

/// One decision tree in packed form, `QTreeCompactEval`'s table (C++
/// `detail::QCompactTree`): `NODES` decision nodes in pre-order, so a
/// decision child always follows its parent, and `LEAVES` distinct leaf
/// values, over `FEATURES` inputs.
///
/// `F` is the feature type (`u8` when every split feature is below 256, else
/// `u16`), `T` the threshold type (the pool's), `R` the reference type
/// ([`CompactRef`]) and `L` the leaf type (`i8`, `i16` or `i32`, the
/// narrowest that holds every leaf value). The repository's tree importer
/// writes these tables; a tree whose root is a leaf has no decision nodes and
/// `root` equal to the leaf tag (leaf 0).
///
/// ```
/// use tinymind::tree::{QCompactTree, QCompactTreeNode};
///
/// // x[0] <= 10 ? 1 : (x[1] <= -5 ? 2 : 3), packed: node 1 follows node 0,
/// // and 0x80 | i is leaf i.
/// static NODES: [QCompactTreeNode<u8, i8, u8>; 2] = [
///     QCompactTreeNode { feature: 0, threshold: 10, left: 0x80, right: 1 },
///     QCompactTreeNode { feature: 1, threshold: -5, left: 0x81, right: 0x82 },
/// ];
/// static LEAVES: [i8; 3] = [1, 2, 3];
/// const TREE: QCompactTree<'static, u8, i8, u8, i8, 2, 3, 2> =
///     QCompactTree { nodes: &NODES, leaves: &LEAVES, root: 0 };
/// const _: () = assert!(TREE.is_valid());
///
/// assert_eq!(TREE.predict(&[10i8, 0]), 1);
/// assert_eq!(TREE.predict(&[11i8, -5]), 2);
/// assert_eq!(TREE.predict(&[11i8, -4]), 3);
/// ```
///
/// Malformed tables are total, as the pool walk is: a reference outside the
/// table, a feature outside the input or a decision child that does not follow
/// its parent ends the walk with 0. The last rule is what makes every walk end
/// without a step count; the C++ builds the table itself and needs no check.
#[derive(Clone, Copy, Debug)]
pub struct QCompactTree<
    'a,
    F,
    T,
    R,
    L,
    const NODES: usize,
    const LEAVES: usize,
    const FEATURES: usize,
> {
    /// The decision nodes, in pre-order.
    pub nodes: &'a [QCompactTreeNode<F, T, R>; NODES],
    /// The distinct leaf values.
    pub leaves: &'a [L; LEAVES],
    /// The root: 0 for a decision root, the leaf tag for a leaf root.
    pub root: R,
}

impl<F, T, R, L, const NODES: usize, const LEAVES: usize, const FEATURES: usize>
    QCompactTree<'_, F, T, R, L, NODES, LEAVES, FEATURES>
{
    /// The value of the leaf that `x` reaches (C++ `QTreeCompactEval::eval`).
    pub fn predict<I: Copy + Into<i32>>(&self, x: &[I; FEATURES]) -> i32
    where
        F: Copy + Into<usize>,
        T: Copy + Into<i32>,
        R: CompactRef,
        L: Copy + Into<i32>,
    {
        const {
            assert!(
                LEAVES > 0 && FEATURES > 0,
                "a tree needs leaves and features"
            )
        };
        let tag = R::LEAF_TAG;
        let mut r: usize = self.root.into();
        // The lowest node the walk may visit next: pre-order puts every
        // decision child after its parent, so the index only grows and the
        // walk ends within NODES steps.
        let mut next = 0;
        while r < tag {
            if r < next {
                return 0;
            }
            let Some(node) = self.nodes.get(r) else {
                return 0;
            };
            let Some(&xv) = x.get(node.feature.into()) else {
                return 0;
            };
            next = r + 1;
            r = if xv.into() <= node.threshold.into() {
                node.left
            } else {
                node.right
            }
            .into();
        }
        self.leaves.get(r - tag).map_or(0, |&v| v.into())
    }
}

/// `is_valid` for each feature and reference type (a `const fn` cannot call
/// the conversion traits of a generic type).
macro_rules! impl_compact_is_valid {
    ($f:ty, $r:ty) => {
        impl<T, L, const NODES: usize, const LEAVES: usize, const FEATURES: usize>
            QCompactTree<'_, $f, T, $r, L, NODES, LEAVES, FEATURES>
        {
            /// Whether the root and every child reference stay inside the
            /// table, every decision child follows its parent and every split
            /// reads a feature below `FEATURES`: then every walk ends at a
            /// leaf, as the C++ table's does.
            pub const fn is_valid(&self) -> bool {
                const fn child_ok(r: $r, parent: usize, nodes: usize, leaves: usize) -> bool {
                    let tag = <$r as CompactRef>::LEAF_TAG;
                    let r = r as usize;
                    if r >= tag {
                        r - tag < leaves
                    } else {
                        r > parent && r < nodes
                    }
                }
                let root = self.root as usize;
                let tag = <$r as CompactRef>::LEAF_TAG;
                if (root >= tag && root - tag >= LEAVES)
                    || (root < tag && (root != 0 || NODES == 0))
                {
                    return false;
                }
                let mut i = 0;
                while i < NODES {
                    let n = &self.nodes[i];
                    if n.feature as usize >= FEATURES
                        || !child_ok(n.left, i, NODES, LEAVES)
                        || !child_ok(n.right, i, NODES, LEAVES)
                    {
                        return false;
                    }
                    i += 1;
                }
                true
            }
        }
    };
}

impl_compact_is_valid!(u8, u8);
impl_compact_is_valid!(u8, u16);
impl_compact_is_valid!(u16, u8);
impl_compact_is_valid!(u16, u16);

#[cfg(test)]
mod tests {
    use super::*;

    const fn split(feature: i16, threshold: i8, left: i16, right: i16) -> QTreeNode<i8> {
        QTreeNode {
            feature,
            threshold,
            left,
            right,
            leaf_value: 0,
        }
    }

    const fn leaf(value: i32) -> QTreeNode<i8> {
        QTreeNode {
            feature: -1,
            threshold: 0,
            left: -1,
            right: -1,
            leaf_value: value,
        }
    }

    #[test]
    fn walk_follows_splits_inclusively() {
        let nodes = [split(0, 0, 1, 2), leaf(-7), leaf(9)];
        assert_eq!(walk_tree(&nodes, 0, &[0i8], 3), -7);
        assert_eq!(walk_tree(&nodes, 0, &[1i8], 3), 9);
        assert_eq!(walk_tree(&nodes, 0, &[-128i8], 3), -7);
        // A root that is a leaf.
        assert_eq!(walk_tree(&nodes, 2, &[0i8], 3), 9);
        // Mixed input and threshold types compare in i32.
        assert_eq!(walk_tree(&nodes, 0, &[200u8], 3), 9);
    }

    #[test]
    fn malformed_pools_are_total() {
        // Child, root and feature out of range give 0.
        let bad_child = [split(0, 0, 5, -1), leaf(1)];
        assert_eq!(walk_tree(&bad_child, 0, &[0i8], 2), 0);
        assert_eq!(walk_tree(&bad_child, 0, &[1i8], 2), 0);
        assert_eq!(walk_tree(&bad_child, -1, &[0i8], 2), 0);
        assert_eq!(walk_tree(&bad_child, 9, &[0i8], 2), 0);
        let bad_feature = [split(3, 0, 1, 1), leaf(1)];
        assert_eq!(walk_tree(&bad_feature, 0, &[0i8], 2), 0);
        // A cycle stops after max_nodes steps and reads that node's leaf_value
        // field, as the C++ does.
        let mut cyclic = [split(0, 0, 1, 1), split(0, 0, 0, 0)];
        cyclic[0].leaf_value = 4;
        cyclic[1].leaf_value = 5;
        assert_eq!(walk_tree(&cyclic, 0, &[0i8], 2), 4);
        assert_eq!(walk_tree(&cyclic, 0, &[0i8], 3), 5);
        assert_eq!(walk_tree(&cyclic, 0, &[0i8], 0), 4);
    }

    static ENSEMBLE: [QTreeNode<i8>; 6] = [
        split(0, 0, 1, 2),
        leaf(10),
        leaf(-10),
        split(1, 5, 4, 5),
        leaf(3),
        leaf(30),
    ];
    const GBDT: QGbdt<'static, i8, 2, 2, 6, 2> = QGbdt {
        nodes: &ENSEMBLE,
        tree_root: &[0, 3],
        tree_class: &[0, 1],
        base_score: Some(&[1, -1]),
    };
    const _: () = assert!(GBDT.is_valid());

    #[test]
    fn ensemble_adds_leaves_per_class() {
        assert_eq!(GBDT.forward(&[0i8, 5]), [11, 2]);
        assert_eq!(GBDT.predict(&[0i8, 5]), 0);
        assert_eq!(GBDT.forward(&[1i8, 6]), [-9, 29]);
        assert_eq!(GBDT.predict(&[1i8, 6]), 1);
        // A tie goes to the lowest class.
        let tie = QGbdt::<'_, i8, 2, 2, 6, 2> {
            base_score: Some(&[0, 7]),
            ..GBDT
        };
        assert_eq!(tie.forward(&[0i8, 5]), [10, 10]);
        assert_eq!(tie.predict(&[0i8, 5]), 0);
        // No base score starts at zero; sums are held at the ends.
        let held = QGbdt::<'_, i8, 2, 2, 6, 2> {
            base_score: Some(&[i32::MAX, 0]),
            ..GBDT
        };
        assert_eq!(held.forward(&[0i8, 5])[0], i32::MAX);
        assert_eq!(held.predict(&[0i8, 5]), 0);
        let none = QGbdt::<'_, i8, 2, 2, 6, 2> {
            base_score: None,
            ..GBDT
        };
        assert_eq!(none.forward(&[0i8, 5]), [10, 3]);
    }

    #[test]
    fn validity() {
        let nodes = [split(1, 0, 1, 2), leaf(0), leaf(0)];
        assert!(QDecisionTree::<'_, i8, 3, 2>::new(&nodes).is_valid());
        assert!(!QDecisionTree::<'_, i8, 3, 1>::new(&nodes).is_valid());
        let child = [split(0, 0, 1, 3), leaf(0), leaf(0)];
        assert!(!QDecisionTree::<'_, i8, 3, 1>::new(&child).is_valid());
        let negative = [split(0, 0, -1, 2), leaf(0), leaf(0)];
        assert!(!QDecisionTree::<'_, i8, 3, 1>::new(&negative).is_valid());
        let bad_class = QGbdt::<'_, i8, 2, 2, 6, 2> {
            tree_class: &[0, 2],
            ..GBDT
        };
        assert!(!bad_class.is_valid());
        // An invalid class index is skipped.
        assert_eq!(bad_class.forward(&[0i8, 5]), [11, -1]);
        let bad_root = QGbdt::<'_, i8, 2, 2, 6, 2> {
            tree_root: &[0, 6],
            ..GBDT
        };
        assert!(!bad_root.is_valid());
        assert_eq!(bad_root.forward(&[0i8, 5]), [11, -1]);
    }
    type Compact<'a, const N: usize, const L: usize> = QCompactTree<'a, u8, i8, u8, i8, N, L, 2>;

    fn node(feature: u8, threshold: i8, left: u8, right: u8) -> QCompactTreeNode<u8, i8, u8> {
        QCompactTreeNode {
            feature,
            threshold,
            left,
            right,
        }
    }

    #[test]
    fn compact_walk_matches_the_pool() {
        // The pool tree of the module example, packed.
        let nodes = [node(0, 10, 0x80, 1), node(1, -5, 0x81, 0x82)];
        let leaves = [1i8, 2, 3];
        let tree: Compact<'_, 2, 3> = QCompactTree {
            nodes: &nodes,
            leaves: &leaves,
            root: 0,
        };
        assert!(tree.is_valid());
        let pool = [
            split(0, 10, 1, 2),
            leaf(1),
            split(1, -5, 3, 4),
            leaf(2),
            leaf(3),
        ];
        for a in -128..=127i8 {
            for b in [-128i8, -6, -5, -4, 0, 127] {
                assert_eq!(tree.predict(&[a, b]), walk_tree(&pool, 0, &[a, b], 5));
            }
        }
        // A leaf root: no decision nodes.
        let lone: Compact<'_, 0, 1> = QCompactTree {
            nodes: &[],
            leaves: &[-7],
            root: 0x80,
        };
        assert!(lone.is_valid());
        assert_eq!(lone.predict(&[0i8, 0]), -7);
        // Wider types: u16 references and features, i32 leaves.
        let wide_nodes = [QCompactTreeNode::<u16, i16, u16> {
            feature: 1,
            threshold: 300,
            left: 0x8000,
            right: 0x8001,
        }];
        let wide: QCompactTree<'_, u16, i16, u16, i32, 1, 2, 2> = QCompactTree {
            nodes: &wide_nodes,
            leaves: &[i32::MIN, i32::MAX],
            root: 0,
        };
        assert!(wide.is_valid());
        assert_eq!(wide.predict(&[0i16, 300]), i32::MIN);
        assert_eq!(wide.predict(&[0i16, 301]), i32::MAX);
    }

    #[test]
    fn malformed_compact_tables_are_total() {
        // is_valid as expected, every walk ends, and the walk from [0, 0].
        fn check(nodes: &[QCompactTreeNode<u8, i8, u8>; 2], root: u8, valid: bool) -> i32 {
            let tree: Compact<'_, 2, 2> = QCompactTree {
                nodes,
                leaves: &[1, 2],
                root,
            };
            assert_eq!(tree.is_valid(), valid, "{nodes:?} root {root}");
            for x in [-1i8, 0, 1] {
                let _ = tree.predict(&[x, x]);
            }
            tree.predict(&[0, 0])
        }
        let good = [node(0, 0, 1, 0x81), node(1, 0, 0x80, 0x81)];
        assert_eq!(check(&good, 0, true), 1);
        // A back edge (cycle) ends with 0 instead of spinning; a
        // self-reference too.
        assert_eq!(check(&[node(0, 0, 1, 1), node(0, 0, 0, 0)], 0, false), 0);
        assert_eq!(
            check(&[node(0, 0, 0, 0), node(0, 0, 0x80, 0x80)], 0, false),
            0
        );
        // Node, leaf, feature and root out of range.
        assert_eq!(
            check(&[node(0, 0, 2, 0x81), node(1, 0, 0x80, 0x81)], 0, false),
            0
        );
        assert_eq!(
            check(&[node(0, 0, 0x85, 0x81), node(1, 0, 0x80, 0x81)], 0, false),
            0
        );
        assert_eq!(
            check(&[node(2, 0, 0x80, 0x81), node(1, 0, 0x80, 0x81)], 0, false),
            0
        );
        // A decision root other than node 0 is not a packed table, though
        // the walk from it is still well defined.
        assert_eq!(check(&good, 1, false), 1);
        assert_eq!(check(&good, 0x82, false), 0);
        // A leaf root is fine; a decision root must be node 0.
        assert_eq!(check(&good, 0x81, true), 2);
    }
}
