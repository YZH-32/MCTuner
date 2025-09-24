"""
This module defines the Node class for the Monte Carlo Tree Search algorithm.
"""
import numpy as np
import math
from typing import List, Optional, Tuple, Any

from .Classifier import Classifier

class Node:
    """
    Represents a single node in the Monte Carlo Tree.

    Each node stores information critical for the MCTS algorithm, including its
    visit count, average value (reward), parent-child relationships, and the
    data samples associated with this region of the search space. It also
    contains a classifier to split the data and guide the search.

    Attributes:
        parent (Optional[Node]): The parent node in the tree. None for the root.
        dims (int): The dimensionality of the search space (number of knobs).
        kernel_type (str): The kernel to be used by the SVM classifier.
        gamma_type (str): The gamma parameter for the SVM kernel.
        id (int): A unique identifier for the node.
        x_bar (float): The average value (mean reward) of samples in this node.
        n (int): The number of times this node has been visited.
        uct (float): The Upper Confidence Bound for Trees (UCT) score.
        classifier (Classifier): A classifier (e.g., SVM) to partition the data.
        kids (List[Node]): A list of child nodes (typically 'good' and 'bad').
        bag (List[Tuple[Any, float]]): A collection of samples (configurations) and their
                                       associated values that fall into this node's region.
        is_svm_splittable (bool): Flag indicating if the data in the bag is sufficient
                                  and separable for an SVM split.
    """
    obj_counter = 0

    def __init__(self, parent: Optional['Node'] = None, dims: int = 0, reset_id: bool = False,
                 kernel_type: str = "rbf", gamma_type: str = "auto"):
        """
        Initializes a new Node.

        Args:
            parent: The parent of this node.
            dims: The dimensionality of the problem space.
            reset_id: If True, resets the global node counter.
            kernel_type: The kernel for the internal SVM classifier.
            gamma_type: The gamma for the internal SVM classifier.
        """
        self.dims = dims
        self.x_bar = float('inf')
        self.n = 0
        self.uct = 0
        self.classifier = Classifier([], self.dims, kernel_type, gamma_type)

        self.parent = parent
        self.kids: List['Node'] = []

        self.bag: List[Tuple[Any, float]] = []
        self.is_svm_splittable = False

        if reset_id:
            Node.obj_counter = 0
        self.id = Node.obj_counter
        Node.obj_counter += 1

    def update_kids(self, good_kid: 'Node', bad_kid: 'Node'):
        """
        Assigns child nodes to this node after a split.

        Args:
            good_kid: The node representing the more promising region of the space.
            bad_kid: The node representing the less promising region.
        """
        assert len(self.kids) == 0, "Node has already been split and has children."
        self.kids.append(good_kid)
        self.kids.append(bad_kid)
        # Ensure the 'good' kid has a higher mean value
        assert self.kids[0].classifier.get_mean() > self.kids[1].classifier.get_mean(), \
            "The 'good' kid must have a higher mean value than the 'bad' kid."

    def is_good_kid(self) -> bool:
        """Checks if this node is the 'good' child of its parent."""
        if self.parent:
            return self.parent.kids[0] == self
        return False

    def is_leaf(self) -> bool:
        """Checks if this node is a leaf node (has no children)."""
        return len(self.kids) == 0

    def update_bag(self, samples: List[Tuple[Any, float]]):
        """
        Updates the node's data bag with new samples and re-evaluates its state.

        Args:
            samples: A list of (configuration, value) tuples.
        """
        if not samples:
            return

        self.bag = samples
        self.classifier.update_samples(self.bag)
        
        # A node is splittable only if it has enough samples for the SVM to work.
        self.is_svm_splittable = self.classifier.is_splittable_svm() if len(self.bag) > 2 else False
        
        self.x_bar = self.classifier.get_mean()
        self.n = len(self.bag)

    def clear_data(self):
        """Removes all samples from the node's bag."""
        self.bag.clear()

    def get_name(self) -> str:
        """Returns a unique string identifier for the node."""
        return f"node{self.id}"

    def get_uct(self, cp: float = 1.0) -> float:
        """
        Calculates the Upper Confidence Bound for Trees (UCT) score.

        This score balances exploration and exploitation. It's high for nodes with
        a high average reward (exploitation) and for nodes that have been visited
        less frequently (exploration).

        Args:
            cp: The exploration constant. A higher value encourages more exploration.

        Returns:
            The UCT score for this node.
        """
        if self.parent is None or self.n == 0:
            return float('inf')
        
        # Standard UCB1 formula
        exploration_term = 2 * cp * math.sqrt(2 * math.log(self.parent.n) / self.n)
        return self.x_bar + exploration_term

    def train_and_split(self) -> Tuple[List[Tuple[Any, float]], List[Tuple[Any, float]]]:
        """
        Trains the internal SVM classifier and splits the node's data bag.

        Returns:
            A tuple containing two lists of samples: (good_kid_data, bad_kid_data).
        """
        assert len(self.bag) >= 2, "Not enough samples to perform a split."
        self.classifier.update_samples(self.bag)
        good_kid_data, bad_kid_data = self.classifier.split_data()
        
        assert len(good_kid_data) + len(bad_kid_data) == len(self.bag), \
            "Data loss occurred during split."
        return good_kid_data, bad_kid_data

    def __str__(self) -> str:
        """Provides a developer-friendly string representation of the node."""
        parent_name = self.parent.get_name() if self.parent else '----'
        kid_names = ' '.join([k.get_name() for k in self.kids]) if self.kids else 'None'

        return (
            f"Node(id={self.id}, "
            f"is_leaf={self.is_leaf()}, "
            f"val={self.x_bar:.4f}, "
            f"uct={self.get_uct():.4f}, "
            f"samples={len(self.bag)}, "
            f"visits={self.n}, "
            f"parent='{parent_name}', "
            f"kids='{kid_names}')"
        )
