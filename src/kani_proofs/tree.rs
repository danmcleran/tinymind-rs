//! Trees: the walk, the ensemble and the validity checks never panic, for any
//! pool (indices in or out of range, cycles), root, class, base score and input.

use crate::tree::{QCompactTree, QCompactTreeNode, QDecisionTree, QGbdt, QTreeNode, walk_tree};

fn any_node() -> QTreeNode<i8> {
    QTreeNode {
        feature: kani::any(),
        threshold: kani::any(),
        left: kani::any(),
        right: kani::any(),
        leaf_value: kani::any(),
    }
}

#[kani::proof]
#[kani::unwind(7)]
fn walk_never_panics() {
    let nodes = [any_node(), any_node(), any_node(), any_node()];
    let x: [i8; 2] = kani::any();
    let max_nodes: usize = kani::any();
    kani::assume(max_nodes <= 6);
    let _ = walk_tree(&nodes, kani::any(), &x, max_nodes);
    let tree = QDecisionTree::<'_, i8, 4, 2>::new(&nodes);
    let _ = (tree.predict(&x), tree.is_valid());
}

#[kani::proof]
#[kani::unwind(5)]
fn ensemble_never_panics() {
    let nodes = [any_node(), any_node(), any_node()];
    let roots: [i16; 2] = kani::any();
    let classes: [i16; 2] = kani::any();
    let base: [i32; 2] = kani::any();
    let gbdt = QGbdt::<'_, i8, 2, 2, 3, 2> {
        nodes: &nodes,
        tree_root: &roots,
        tree_class: &classes,
        base_score: if kani::any() { Some(&base) } else { None },
    };
    let x: [i8; 2] = kani::any();
    let _ = (gbdt.forward(&x), gbdt.predict(&x), gbdt.is_valid());
}

fn any_packed() -> QCompactTreeNode<u8, i8, u8> {
    QCompactTreeNode {
        feature: kani::any(),
        threshold: kani::any(),
        left: kani::any(),
        right: kani::any(),
    }
}

/// A packed tree never panics and every walk ends, for any table (back
/// edges included) and root; and a table `is_valid` accepts always ends at
/// one of its leaves, as the C++ table does.
#[kani::proof]
#[kani::unwind(5)]
fn compact_walk_never_panics() {
    let nodes = [any_packed(), any_packed(), any_packed()];
    let leaves: [i8; 3] = kani::any();
    let tree = QCompactTree::<'_, u8, i8, u8, i8, 3, 3, 2> {
        nodes: &nodes,
        leaves: &leaves,
        root: kani::any(),
    };
    let x: [i8; 2] = kani::any();
    let v = tree.predict(&x);
    if tree.is_valid() {
        assert!(leaves.iter().any(|&l| i32::from(l) == v));
    }
}
