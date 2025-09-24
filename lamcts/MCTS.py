"""
This module implements the LaMCTS (Large-scale Multi-tree Cognitive T-junction Search) Tuner.
"""
import logging
import numpy as np
from typing import List, Tuple, Callable, Any

from .Node import Node
from .utils import latin_hypercube, from_unit_cube

# Configure logging for better traceability
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MCTuner:
    """
    Implements the Monte Carlo Tree Search (MCTS) based tuning algorithm.

    This class orchestrates the tuning process by building and traversing a search
    tree. It uses a strategy of dynamically splitting the search space based on
    the performance of sampled configurations, guided by an SVM classifier within
    each node.

    The main loop consists of:
    1. Dynamically restructuring the tree based on all collected samples.
    2. Selecting a promising leaf node using the UCT metric.
    3. Proposing new configurations to evaluate from the selected leaf's region.
    4. Evaluating the new configurations and backpropagating the results.

    Attributes:
        dims (int): The number of dimensions (knobs) in the search space.
        lb (np.ndarray): The lower bounds for each knob.
        ub (np.ndarray): The upper bounds for each knob.
        func (Callable): The objective function to be minimized. It takes a
                         configuration and returns a performance metric.
        Cp (float): The exploration constant for the UCT formula.
        leaf_size (int): The minimum number of samples a leaf node must have
                         before it can be split.
        samples (List[Tuple[Any, float]]): A list of all evaluated configurations
                                           and their corresponding performance values.
        root (Node): The root of the search tree.
        best_value (float): The best performance value found so far.
        best_sample (Any): The configuration corresponding to the best value.
    """
    def __init__(self, lb: np.ndarray, ub: np.ndarray, dims: int, n_inits: int,
                 func: Callable, Cp: float = 1.0, leaf_size: int = 20,
                 kernel_type: str = "rbf", gamma_type: str = "auto", solver_type: str = 'bo'):
        """
        Initializes the MCTuner.

        Args:
            lb: Lower bounds of the search space.
            ub: Upper bounds of the search space.
            dims: Dimensionality of the search space.
            n_inits: Number of initial random samples to collect.
            func: The objective function to minimize.
            Cp: UCT exploration constant.
            leaf_size: Minimum samples in a leaf before splitting.
            kernel_type: SVM kernel type for node classifiers.
            gamma_type: SVM gamma type for node classifiers.
            solver_type: The method for proposing new samples ('bo' for Bayesian Optimization).
        """
        self.dims = dims
        self.lb = lb
        self.ub = ub
        self.func = func
        self.Cp = Cp
        self.leaf_size = leaf_size
        self.kernel_type = kernel_type
        self.gamma_type = gamma_type
        self.solver_type = solver_type

        self.samples: List[Tuple[Any, float]] = []
        self.nodes: List[Node] = []
        
        self.best_value = float("inf")
        self.best_sample = None
        self.best_value_trace = []
        self.sample_counter = 0

        # Setup the root of the tree
        self.root = self._create_node(parent=None, reset_id=True)
        
        logging.info("MCTuner initialized. Starting initial sampling...")
        self._initial_sampling(n_inits)

    def _create_node(self, parent: Node, reset_id: bool = False) -> Node:
        """Factory method to create a new node and add it to the nodes list."""
        node = Node(parent=parent, dims=self.dims, reset_id=reset_id,
                    kernel_type=self.kernel_type, gamma_type=self.gamma_type)
        self.nodes.append(node)
        return node

    def _initial_sampling(self, n_inits: int):
        """
        Generates and evaluates an initial set of samples using Latin Hypercube Sampling.
        This helps to seed the search space before starting the MCTS process.
        """
        logging.info(f"Collecting {n_inits} initial samples using Latin Hypercube Sampling.")
        init_points = latin_hypercube(n_inits, self.dims)
        init_points = from_unit_cube(init_points, self.lb, self.ub)

        for point in init_points:
            self._evaluate_and_collect(point)
        
        logging.info(f"Initial sampling complete. Best value so far: {self.best_value:.4f}")

    def _evaluate_and_collect(self, sample: Any, value: float = None):
        """
        Evaluates a sample using the objective function and records the result.
        The objective is minimization, so lower values are better.
        """
        if value is None:
            value = self.func(sample)
        
        if value < self.best_value:
            self.best_value = value
            self.best_sample = sample
            self.best_value_trace.append((self.best_value, self.sample_counter))
            logging.info(f"New best value found: {self.best_value:.4f} at iteration {self.sample_counter}")

        self.samples.append((sample, value))
        self.sample_counter += 1
        return value

    def _rebuild_tree(self):
        """
        Reconstructs the entire search tree from scratch based on all collected samples.
        This 'dynamic treeify' process ensures the tree structure always reflects the
        current understanding of the search space.
        """
        logging.info("Rebuilding the search tree with all collected samples.")
        # Reset tree structure but keep collected samples
        self.nodes.clear()
        self.root = self._create_node(parent=None, reset_id=True)
        self.root.update_bag(self.samples)

        while True:
            splittable_nodes = [
                node for node in self.nodes
                if node.is_leaf() and len(node.bag) > self.leaf_size and node.is_svm_splittable
            ]
            if not splittable_nodes:
                break  # No more nodes can be split

            for parent_node in splittable_nodes:
                logging.debug(f"Splitting node {parent_node.id} with {len(parent_node.bag)} samples.")
                good_data, bad_data = parent_node.train_and_split()

                if not good_data or not bad_data:
                    logging.warning(f"Node {parent_node.id} split resulted in an empty child bag. Skipping split.")
                    continue

                good_kid = self._create_node(parent=parent_node)
                bad_kid = self._create_node(parent=parent_node)
                
                good_kid.update_bag(good_data)
                bad_kid.update_bag(bad_data)
                
                parent_node.update_kids(good_kid, bad_kid)
        
        logging.info(f"Tree rebuilt. Total nodes: {len(self.nodes)}")
        self.print_tree()

    def select_leaf(self) -> Tuple[Node, List]:
        """
        Selects a leaf node to explore by traversing from the root down the tree.
        At each step, it chooses the child with the highest UCT score.

        Returns:
            A tuple containing the selected leaf node and the path taken to reach it.
        """
        current_node = self.root
        path = []
        
        while not current_node.is_leaf():
            uct_scores = [child.get_uct(self.Cp) for child in current_node.kids]
            best_child_idx = np.argmax(uct_scores)
            
            path.append((current_node, best_child_idx))
            current_node = current_node.kids[best_child_idx]
            logging.debug(f"Selected node {current_node.get_name()} with UCT {uct_scores[best_child_idx]:.3f}")
            
        logging.info(f"Selected leaf node {current_node.id} for exploration.")
        return current_node, path

    def backpropagate(self, leaf: Node, value: float):
        """
        Propagates the result of a simulation back up the tree from a leaf node.
        Updates the visit counts and average values of all nodes on the path to the root.
        """
        node = leaf
        while node is not None:
            # Recompute the mean value and increment the visit count
            node.x_bar = (node.x_bar * node.n + value) / (node.n + 1)
            node.n += 1
            node = node.parent

    def search(self, iterations: int):
        """
        The main search loop of the MCTS algorithm.

        Args:
            iterations: The total number of samples to collect.
        """
        for i in range(self.sample_counter, iterations):
            logging.info(f"\n{'='*20}\nIteration: {i+1}/{iterations}\n{'='*20}")
            
            # 1. Rebuild the tree with the latest data
            self._rebuild_tree()
            
            # 2. Select a promising leaf node
            leaf, path = self.select_leaf()
            
            # 3. Propose and evaluate new samples from this leaf's region
            if self.solver_type == 'bo':
                # Use Bayesian Optimization to propose the next sample
                new_samples = leaf.classifier.propose_samples_bo(1, path, self.lb, self.ub, self.samples)
            else:
                raise NotImplementedError(f"Solver type '{self.solver_type}' is not implemented.")

            for sample in new_samples:
                value = self._evaluate_and_collect(sample)
                # 4. Backpropagate the result
                self.backpropagate(leaf, value)

            logging.info(f"Total samples collected: {len(self.samples)}")
            logging.info(f"Current best value: {self.best_value:.4f}")

    def print_tree(self):
        """Prints a summary of the current tree structure for debugging."""
        logging.debug("Current MCTS Tree Structure:")
        for node in self.nodes:
            logging.debug(node)




