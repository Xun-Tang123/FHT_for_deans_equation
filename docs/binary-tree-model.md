# Binary-tree model

This page records the binary assumptions that are structural in the current implementation. It is not only a bug list. It is the boundary description for replacing the current binary `WaveletFHT` with the arbitrary-tree tensor-network version.

## 1. Dyadic signal layout

`fht_deans.wavelets.haar` requires `d = 2^(L+1)` and repeatedly splits coordinates into pairs. The flattened coefficient layout in `custom_flatten` is likewise dyadic. So the wavelet-side representation is already built around a binary hierarchy before the tensor-network code is called.

## 2. Tree navigation hard-codes two children

`fht_deans.core.tree.child` accepts `child_id` in `{1, 2}` and returns either the left or right child. Parent indices use `ceil(k / 2)`, which is another binary-tree artifact. The same logic appears again inside `WaveletFHT.parent()` and `WaveletFHT.child()`.

## 3. Internal tensor cores are ternary

The internal core convention in `WaveletFHT` is `(parent_bond, child1_bond, child2_bond)`. That is exactly right for a binary tree and exactly too narrow for an arbitrary tree.

## 4. Message passing unpacks exactly two child messages

`WaveletFHT.unpack_child_message()` returns `msg1, msg2` for internal nodes. Upward and downward message updates contract those two messages explicitly. The evaluation logic is therefore written for arity two, not for a general list of children.

## 5. Constructor algorithms call child 1 and child 2 directly

Both `wavelet_fht_sketch.py` and `wavelet_fht_interpolation.py` fetch `child(node, 1)` and `child(node, 2)` throughout sketch construction, system assembly, and pseudoinverse solves. The randomized neighborhood logic is binary as well.

## 6. Tests only exercise the binary case

The current tests validate 2-child navigation, dyadic Haar transforms, and the existing full pipeline. They do not provide a generic tree contract yet.

## Migration implication

“Support arbitrary tree structure” breaks into at least four concrete subproblems:

1. define a tree representation that can name arbitrary children cleanly,
2. redesign internal core shapes and contractions for variable arity,
3. decide whether the Haar/dyadic coefficient layout remains fixed or is also generalized,
4. rewrite tests around tree-structure invariants rather than left/right child assumptions.

The current repo is therefore best read as a correct binary baseline, not as a tree-generic implementation with a few missing hooks. The migration target is the tensor-network code itself, especially `src/fht_deans/tensors/wavelet_fht.py`, and not merely the helper functions in `core/tree.py`.

## Value evidence

The binary baseline is also the evidence boundary. Where the future arbitrary-tree implementation overlaps with the current binary setting, it should reproduce the current outputs to within machine precision. That overlap test is what tells us the migration preserved the working model rather than only rewriting its structure.

## Next

Use [llms.txt](llms.txt) for the shortest reading route, or open [Reference: Python API](reference/python-api.rst) for the module surfaces.
