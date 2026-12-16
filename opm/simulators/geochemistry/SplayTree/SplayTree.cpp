/*
 * MIT License
 *
 * Copyright (C) 2025 Aksel Hiorth
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
*/
#include <opm/simulators/geochemistry/SplayTree/SplayTree.h>

#include <algorithm>

SplayTree::SplayTree(int mineral_key, int num_key, int num_values)
: mineral_combination_key_(mineral_key)
, num_key_(num_key)
, num_values_(num_values)
{
    new_key_.resize(num_key_);

    nil_node_ = new TreeNode(num_key_);
    nil_node_->left_ = nil_node_;
    nil_node_->right_ = nil_node_;
    header_ = new TreeNode(); // No need to store any values, only children are set during splaying.
    root_ = nil_node_;

    new_node_ = new TreeNode(num_key_);
    numberOfTreeNodes_ = 1;
}

SplayTree::~SplayTree()
{
    destroyTreeNode(root_);
    if(nil_node_)   delete nil_node_;
    if(header_)     delete header_;
    if(new_node_)   delete new_node_;
}

TreeNode* SplayTree::root()
{
    return root_;
}

int SplayTree::mineralCombinationKey() const
{
    return mineral_combination_key_;
}

std::size_t SplayTree::numberOfTreeNodes() const
{
    return numberOfTreeNodes_;
}

std::size_t SplayTree::numberOfLookups() const
{
    return num_success_lookup_;
}

/** 
* @param [in] key: New key that was generated prior to calling this function.
* @return: True iff the input key did not already exist in the splay tree,
*          meaning that a new solution has to be computed.
*/
bool SplayTree::SplayNewKey(std::vector<int> key)
{
    new_key_ = std::move(key);

    copy_from_vector_to_vector(new_key_, new_node_->key_);  // Copy key.

    if (root_ == nil_node_)
    {
        new_node_->left_ = nil_node_;
        new_node_->right_ = nil_node_;
        root_ = new_node_;

        return true;  // The tree was empty, so the key is certainly new.
    }

    // Otherwise, if tree is non-empty, continue...
    ++num_success_lookup_;

    copy_from_vector_to_vector(new_key_, nil_node_->key_);  // Copy key.

    header_->left_ = nil_node_;
    header_->right_ = nil_node_;

    TreeNode* left_tree_max = header_;
    TreeNode* right_tree_min = header_;
    while (compare_vectors(new_key_, root_->key_) != Comparison::EQUAL)
    {
        if (compare_vectors(new_key_, root_->key_) == Comparison::LEFT_SMALLER)
        {
            if (compare_vectors(new_key_, root_->left_->key_) == Comparison::LEFT_SMALLER)
            {
                rotateLeftChildOfRoot();
            }

            if (root_->left_ == nil_node_) break;

            // Link right
            right_tree_min->left_ = root_;
            right_tree_min = root_;
            root_ = root_->left_;
        }
        else
        {
            if (compare_vectors(new_key_, root_->right_->key_) == Comparison::LEFT_LARGER)
            {
                rotateRightChildOfRoot();
            }

            if (root_->right_ == nil_node_) break;

            // Link left
            left_tree_max->right_ = root_;
            left_tree_max = root_;
            root_ = root_->right_;
        }
    }

    // Reassemble
    //  - Right child of header_ points to left tree.
    //  - Left child of header_ points to right tree.
    left_tree_max->right_ = root_->left_;
    right_tree_min->left_ = root_->right_;
    root_->left_ = header_->right_;
    root_->right_ = header_->left_;

    if (compare_vectors(new_key_, root_->key_) == Comparison::LEFT_SMALLER)
    {
        new_node_->left_ = root_->left_;
        new_node_->right_ = root_;
        root_->left_ = nil_node_;
        root_ = new_node_;
    }
    else if (compare_vectors(new_key_, root_->key_) == Comparison::LEFT_LARGER)
    {
        new_node_->right_ = root_->right_;
        new_node_->left_ = root_;
        root_->right_ = nil_node_;
        root_ = new_node_;
    }

    return (root_ == new_node_);  // If false, it means the key already existed in the tree.
}

/** Must only be called when the root is the same as new_node.
 *
 * Stores the values of a whole solve and the mineral set it ended on. That set differs from the
 * tree's own (the minerals the caller held) when the solve seeded a new supersaturated mineral;
 * CGeoChemIF::SolveChem_I then reads the values from this node and the mineral basis of that set.
 * Before D-49 such a node kept no values and the call went on in the tree of the new set. */
void SplayTree::insertValues(int new_mineral_combination_key, double* new_values)
{
    assert(root_ == new_node_);
    assert(num_values_ > 0);

    root_->val_.resize(num_values_); // Note: This is needed.

    for(int i=0; i < num_values_; ++i)
    {
        root_->val_[i] = new_values[i];
    }
    root_->mineral_combination_key_ = new_mineral_combination_key;

    new_node_ = new TreeNode(num_key_);
    ++numberOfTreeNodes_;
}

/**
 * Takes back the node that the last SplayNewKey() linked in as the root when it returned true,
 * instead of filling it with insertValues(). Used when no valid solution exists for the new key
 * (the solver did not converge, or threw): the tree must not keep a node that later look-ups of
 * the same key would find and replay.
 *
 * The node is an ordinary root at this point, so it is removed by the usual deletion of a BST
 * root; new_node_ keeps pointing at it and is reused by the next new key, and
 * numberOfTreeNodes_ is unchanged (it only grows in insertValues()). After SplayNewKey() the old
 * root hangs below the new node with one empty side (its left side when it went right, its right
 * side when it went left), so one of the first two branches applies and the removal is O(1).
 *
 * Must only be called when the root is new_node_ (directly after SplayNewKey() returned true).
 */
void SplayTree::discardNewKey()
{
    assert(root_ == new_node_);

    TreeNode* left = root_->left_;
    TreeNode* right = root_->right_;

    if (right != nil_node_ && right->left_ == nil_node_)
    {   // The right child is the smallest key above the removed one: it becomes the root.
        right->left_ = left;
        root_ = right;
    }
    else if (left != nil_node_ && left->right_ == nil_node_)
    {   // The left child is the largest key below the removed one: it becomes the root.
        left->right_ = right;
        root_ = left;
    }
    else if (left == nil_node_)
    {   // Covers the tree that held only the new node (both sides nil).
        root_ = right;
    }
    else
    {   // General case (not produced by SplayNewKey()): hang the right subtree below the
        // largest key of the left subtree.
        TreeNode* max_left = left;
        while (max_left->right_ != nil_node_) max_left = max_left->right_;
        max_left->right_ = right;
        root_ = left;
    }

    new_node_->left_ = nullptr;
    new_node_->right_ = nullptr;
}

void SplayTree::rotateLeftChildOfRoot()
{
    TreeNode* tmp = root_;
    root_ = tmp->left_;
    tmp->left_ = root_->right_;
    root_->right_ = tmp;
}

void SplayTree::rotateRightChildOfRoot()
{
    TreeNode* tmp = root_;
    root_ = tmp->right_;
    tmp->right_ = root_->left_;
    root_->left_ = tmp;
}

/**
 * Frees the subtree below node. Iterative, with no stack: a splay tree can be a chain as deep as
 * its node count (keys inserted in order leave each old root as the only child of the new one),
 * and the recursion this replaces would then overflow the call stack. The size limit of the
 * lookup table (GeochemicalSolutionsManager::clearTrees()) frees trees of millions of nodes in a
 * run. Each step either rotates the left child up (one more node on the right spine, nothing
 * freed) or frees a node without a left child and goes on with its right child, so every node is
 * visited a bounded number of times.
 *
 * nil_node_, header_ and new_node_ are freed by the destructor itself. new_node_ is never inside
 * the tree when this runs (it is linked in only between SplayNewKey() and insertValues() or
 * discardNewKey()); if it were, it is passed over and its right side still freed.
 */
void SplayTree::destroyTreeNode(TreeNode* node)
{
    while (node && node != nil_node_)
    {
        if (node->left_ && node->left_ != nil_node_)
        {   // Rotate right: the left child becomes the subtree's root.
            TreeNode* left = node->left_;
            node->left_ = left->right_;
            left->right_ = node;
            node = left;
        }
        else
        {
            TreeNode* right = node->right_;
            if (node != header_ && node != new_node_) delete node;
            node = right;
        }
    }
}
