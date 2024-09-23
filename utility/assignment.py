from typing import List, Tuple

import numpy as np


class KeyVal:
    def __init__(self, key: int=None, val: float=None):
        """ A class that encapsulates a key and a value, which could be an instance of a handle class.
            It is assumed that standard comparison operations can be performed on the keys. This class
            is useful for inserting elements into a BinaryHeap or other data structure that requires a
            key and a value. 

            Instances of the KeyVal class can be compared to each other by key or to
            other objects that have the same type of key. For example,
            keyVal1<keyVal2 will compare the two objects by their keys.

            December 2013 David F. Crouse, Naval Research Laboratory, Washington D.C.
            (UNCLASSIFIED) DISTRIBUTION STATEMENT A. Approved for public release.
        """
        self.key = key
        self.val = val
        
    def __lt__(self, other: "KeyVal") -> bool:
        if type(other) == KeyVal:
            return self.key < other.key
        else:
            return self.key < other
    
    def __gt__(self, other: "KeyVal") -> bool:
        if type(other) == KeyVal:
            return self.key > other.key
        else:
            return self.key > other
    
    def __le__(self, other: "KeyVal") -> bool:
        if type(other) == KeyVal:
            return self.key <= other.key
        else:
            return self.key <= other.key
    
    def __ge__(self, other: "KeyVal") -> bool:
        if type(other) == KeyVal:
            return self.key >= other.key
        else:
            return self.key >= other.key
        
    def __ne__(self, other: "KeyVal") -> bool:
        if type(other) == KeyVal:
            return self.key != other.key
        else:
            return self.key != other.key
        
    def __eq__(self, other: "KeyVal") -> bool:
        if type(other) == KeyVal:
            return self.key == other.key
        else:
            return self.key == other


class BinaryHeap:
    def __init__(self, intialize_max_size: int=1, is_max_heap: bool=True):
        """ An implementation of a priority queue as a binary heap. A
            priority queue is a data structure that allows one to easily
            get/ remove the maximum or minimum item in the queue.
            
            The methods of the class are generally based on the implementation
            described in Chapter 6.4 of [1].
            
            The class makes use of the KeyValue class for storing keys associated with
            values. The entire heap is stored in an array, which can be preallocated
            to the maximum size and thus be efficient.
            
            REFERENCES:
            [1] M.A.Weiss, Data Structures and Algorithm Analysis in C++, 2nd ed.
                Reading, MA: Addison-Wesley, 1999.
            
            December 2013 David F. Crouse, Naval Research Laboratory, Washington D.C.
            (UNCLASSIFIED) DISTRIBUTION STATEMENT A. Approved for public release.

        Args:
            intialize_max_size (int): The amount of room preallocated for the binary heap.
                                      If omitted, then a size-1 heap is preallocated. Defaults to 1.
            is_max_heap (bool): A boolean value indicating whether the top of the heap is a maximum
                                or a minimum value. The default if not specified is maximum.
        """
        self.heap_array = np.array([KeyVal() for i in range(intialize_max_size)], dtype=object)
        self._num_in_heap = 0
        self.is_max_heap = is_max_heap
        
    @property
    def num_in_heap(self) -> int:
        """ Returns the number of elements in the heap
        """
        return self._num_in_heap

    @property
    def isEmpty(self):
        """ Returns true if the number of elements in the heap is 0
        """
        return self._num_in_heap == 0
    
    # @num_in_heap.setter
    # def num_in_heap(self, num):
    #     self._num_in_heap = num
    
    # def buildHeapFromKeysData(self, key_array: np.ndarray, data_array: np.ndarray) -> None:
    #     """ Build the heap from given data. If the heap was already initialized, it will be destroyed.

    #     Args:
    #         key_array (np.ndarray): A kX1 array of key values.
    #         data_array (np.ndarray): A linear cell array or a vector containing the data associated with each
    #                                  key value.
    #     """
    #     num_keys = len(key_array)
    #     self.num_in_heap = num_keys
    #     self.heap_array[num_keys] = KeyVal
    
    def insert(self, key: int, value: float) -> None:
        """ Insert an entry with a specific key and value into the heap.  

        Args:
            key (int): Key value
            value (float): Value

        """
        self._num_in_heap = self._num_in_heap + 1
        hole = self._num_in_heap
        
        if self.is_max_heap:
            while hole > 1 and key > self.heap_array[int(np.floor((hole-2)/2))]:
                self.heap_array[hole-1] = self.heap_array[int(np.floor((hole-2)/2))]
                hole = int(np.floor(hole/2))
        else:
            while hole > 1 and key < self.heap_array[int(np.floor((hole-2)/2))]:
                self.heap_array[hole-1] = self.heap_array[int(np.floor((hole-2)/2))]
                hole = int(np.floor(hole/2))
        self.heap_array[hole-1] = KeyVal(key, value)
    
    def getTop(self) -> KeyVal:
        """ Return the key-value pair at the top of the heap as a KeyVal object. If the heap is a max heap,
            then it is the element with the largest key. Otherwise, it is the element with the smallest key.
            If the heap is empty, then an empty matrix is returned.

        Returns:
            int: The key
            float: The value
        """
        if self._num_in_heap > 0:
            return self.heap_array[0]
        else:
            return None
    
    def deleteTop(self) -> KeyVal:
        """ Remove the top element of heap heap (the one that getTop would return) and return the key and value
            of the element as a KeyVal object.

        Returns:
            KeyVal: The top element
        """
        if self._num_in_heap == 0:
            return None
        key_val = self.heap_array[0]
        self.heap_array[0] = self.heap_array[self._num_in_heap-1]
        self._num_in_heap = self._num_in_heap - 1
        self._percolateDown(1)
        return key_val
        
        
    def _percolateDown(self, hole: int) -> None:
        """ Rotates the heap

        Args:
            hole (int): _description_

        Returns:
            _type_: _description_
        """
        temp = self.heap_array[hole-1]
        if self.is_max_heap:
            while 2*hole <= self._num_in_heap:
                child = 2*hole
                if child != self._num_in_heap and self.heap_array[child] > self.heap_array[child-1]:
                    child = child + 1
                if self.heap_array[child-1] > temp:
                    self.heap_array[hole-1] = self.heap_array[child-1]
                else:
                    break
                hole = child 
        else:
            while 2*hole <= self._num_in_heap:
                child = 2*hole
                if child != self._num_in_heap and self.heap_array[child] < self.heap_array[child-1]:
                    child = child + 1
                if self.heap_array[child-1] < temp:
                    self.heap_array[hole-1] = self.heap_array[child-1]
                else:
                    break
                hole = child
        self.heap_array[hole-1] = temp
        

def kBest2DAssign(C: np.ndarray, k: int, maximize: bool=False) -> Tuple[np.ndarray, np.ndarray, float]:
    """ Find the k lowest (or highest) cost 2D assignments for the
        two-dimensional assignment problem with a rectangular cost matrix C.

    Args:
        C (np.ndarray): A [n_row x n_col] cost matrix that does not contain any NaNs and where the largest
                        finite element minus the smallest element is a finite quantity (does not overflow)
                        when performing minimization and where the smallest finite element minus the
                        largest element is finite when performing maximization. Forbidden assignments can
                        be given costs of +Inf for minimization and -Inf for maximization.
        k (int): The number >=1 of hypotheses to generate. If k is more than the total number of unique
                 hypotheses, then all possible hypotheses will be returned.
        maximize (bool, optional): If true, the minimization problem is transformed into a maximization
                                   problem. Defaults to False.

    Returns:
        np.ndarray: A [n_row x k] vector where the entry in each element is an assignment of the element in
                    that row to a column. -1 entries signify unassigned rows.
        np.ndarray: A [n_col x k] vector where the entry in each element is an assignment of the element
                     in that column to a row. -1 entries signify unassigned columns.
        float: A kX1 vector containing the sum of the values of the assigned elements in C for all of the
               hypotheses.
    
    This is an implementation of Murty's method, which is described in [1].
    The algorithm relies on the existence of a 2D assignment algorithm. The 2D
    assignment algorithm of [2] is used. Additionally, the dual variable
    inheritance methods described in [3] is used to reduce the computational
    complexity of the technique.
    
    Murty's algorithm runs 2D assignment algorithms a number of times with an
    increasing number of constraints. Much of the assignment code is in the
    handle subclass MurtyData. Instances of MurtyData are stored in an ordered
    list implemented using the BinaryHeap class.
    
    DISCLAIMER: 
    Taken from the course: Multi-Object Tracking for Automotive Systems on edX 2022

    EXAMPLE:
    This is the example used in [1]. We show how to turn the col_for_row and
    row_for_col outputs into the tuples as shown in the paper.
    C = np.array([[7,   51,  52,  87,  38,  60,  74,  66,   0   20],
                  [50,  12,   0,  64,   8,  53,   0,  46,  76,  42],
                  [27,  77,   0,  18,  22,  48,  44,  13,   0,  57],
                  [62,   0,   3,   8,   5,   6,  14,   0   26,  39],
                  [ 0,  97,   0,   5,  13,   0,  41,  31,  62,  48],
                  [79,  68,   0,   0,  15,  12,  17,  47,  35,  43],
                  [76,  99,  48,  27,  34,   0,   0,   0,  28,   0],
                  [ 0,  20,   9,  27,  46,  15,  84,  19,   3,  24],
                  [56,  10,  45,  39,   0,  93,  67,  79,  19,  38],
                  [27,   0,  39,  53,  46,  24,  69,  46,  23,   1]]
    num_sol = 2
    col_for_row, row_for_col, gain = kBest2DAssign(C, num_sol)
    N,_ = C.shape # It is a square matrix.
    tuples = np.zeros((2, N, num_sol))
    for cur_sol in range(num_sol)
        for cur_row in range(N):
            tuples[1, cur_row, curSol] = cur_row
            tuples[2, cur_row, curSol] = col_for_row[cur_row, cur_sol]
    # The costs of the two solutions are
    print(gain)
    # The tuples of each solution are:
    print(tuples[:,:,1])
    print(tuples[:,:,2])
    # One will see that the gain and tuples match the paper.
    
    
    REFERENCES:
    [1] K. G. Murty, "An algorithm for ranking all the assignments in order of
        increasing cost," Operations Research, vol. 16, no. 3, pp. 682-687,
        May-Jun. 1968.
    [2] D. F. Crouse, "On Implementing 2D Rectangular Assignment Algorithms,"
        IEEE Transactions on Aerospace and Electronic Systems, vol. 52, no. 4,
        pp. 1679-1696, Aug. 2016.
    [3] M. L. Miller, H. S. Stone, and J. Cox, Ingemar, "Optimizing Murty's
        ranked assignment method," IEEE Transactions on Aerospace and
        Electronic Systems, vol. 33, no. 3, pp. 851-862, Jul. 1997.
    
    October 2013 David F. Crouse, Naval Research Laboratory, Washington D.C.
    (UNCLASSIFIED) DISTRIBUTION STATEMENT A. Approved for public release.
    """
    
    n_row, n_col = C.shape
    
    # The cost matrix must have all non-negative elements for the assignment
    # algorithm to work. This forces all of the elements to be positive. The
    # delta is added back in when computing the gain in the end.
    if maximize:
        C_delta = np.max(C)
        C = -C + C_delta
    else:
        C_delta = np.min(C)
        C = C - C_delta

    did_flip = False
    if n_row > n_col:
        C = C.T
        temp = n_row
        n_row = n_col
        n_col = temp
        did_flip = True
    
    col_for_row_best = np.ones((n_row,k), dtype=int)*(-1) # The assignment of rows to columns in each of the k-hypotheses.
    row_for_col_best = np.ones((n_col,k), dtype=int)*(-1) # The assignment of columns to rows in each of the k-hypotheses.
    gain_best = np.ones(k)*(-1) # The costs of each of the k-hypotheses.
    
    # Step 1: Find the best assignment. It will become the root from which everything else splits.
    # MUST PAD IT TO MAKE IT SQUARE, because we are using suboptimal dual variables.
    n_pad = n_col-n_row
    C = np.concatenate((C, np.zeros((n_pad, n_col))))

    LC_hyp = MurtyData(C, n_row)

    # Check for feasibility.
    if LC_hyp.gain_full == -1:
        col_for_row_best = np.array([])
        row_for_col_best = np.array([])
        gain_best = -1
        return col_for_row_best, row_for_col_best, gain_best
    
    col_for_row_best[:, 0] = LC_hyp.col_for_row_LC_full[0:n_row]
    row_for_col_best[:, 0] = LC_hyp.row_for_col_LC_full
    gain_best[0] = LC_hyp.gain_full
    
    hyp_list = BinaryHeap(500, False)
    hyp_list.insert(LC_hyp, np.array([]))
    for cur_sweep in range(1, k):
        # We have to successively split the LC hypothesis either k times or until splitting is no longer possible
        # and get rid of the hypothesis from the list.
        smallest_sol = hyp_list.deleteTop()
        
        smallest_sol.key.split(hyp_list)
        
        # Save the ordered best solutions.
        smallest_sol=hyp_list.getTop()
        if hyp_list.num_in_heap != 0:
            col_for_row_best[:, cur_sweep] = smallest_sol.key.col_for_row_LC_full[0:n_row]
            row_for_col_best[:, cur_sweep] = smallest_sol.key.row_for_col_LC_full
            gain_best[cur_sweep] = smallest_sol.key.gain_full
        else:
            # Reduce the matrix to the number that are actually found.
            col_for_row_best = col_for_row_best[:, 0:cur_sweep]
            row_for_col_best = row_for_col_best[:, 0:cur_sweep]
            gain_best = gain_best[:cur_sweep]
            break # All possible hypotheses have been enumerated.
    
    # Free the list.
    del hyp_list
    
    # Set the indices corresponding to padded values to zero.
    if n_pad > 0:
        sel = row_for_col_best > (n_row - 1)
        row_for_col_best[sel] = -1
    
    # Adjust the gain for the initial offset of the cost matrix.
    if maximize:
        gain_best = -gain_best + C_delta*n_row
    else:
        gain_best = gain_best + C_delta*n_row
    
    if did_flip:
        temp = row_for_col_best
        row_for_col_best = col_for_row_best
        col_for_row_best = temp
    
    return col_for_row_best, row_for_col_best, gain_best




class MurtyData:
    """A class to hold data used in implementing Murty's Algorithm using an efficient algorithm that
       inherits the dual variables from the shortest path 2D assignment algorithm at the previous step.
       This file includes and uses the function ShortestPathUpdate to update a partial assignment. Most
       people will be more interested in directly using the function kBest2DAssign than using this helper class.
       
       October 2013 David F. Crouse, Naval Research Laboratory, Washington D.C.
       (UNCLASSIFIED) DISTRIBUTION STATEMENT A. Approved for public release.
       
    Args:
        A (np.ndarray): The cost matrix
        num_var_row (np.ndarray): The number of rows in A before the dummy rows.
        active_row (np.ndarray): The row whose assignment is not fixed. All rows after active_row can be reassigned
        forbidden_active_cols (np.ndarray): A column to which the unassigned row can not be assigned
        col_for_row_init (np.ndarray): The initial row assignment (including the forbidden one)
        row_for_col_init (np.ndarray): The initial column assignment (including the forbidden one)
        col_to_scan (np.ndarray): A list of the columns that can be considered for the new assignment problem. 
                                  It is all columns that were not assigned in a subproblem.
        u_init (float): The initial value of the dual variables.
        v_init (float): The initial value of the dual variables.
        

    """
    def __init__(self, A: np.ndarray, num_var_row: np.ndarray, active_row: np.ndarray=None, forbidden_active_cols: np.ndarray=None, 
                 col_for_row_init: np.ndarray=None, row_for_col_init: np.ndarray=None, col_to_scan: np.ndarray=None,
                 u_init: float=None, v_init: float=None):
        
        _, num_col = A.shape
        self.A = A # The FULL assignment matrix
        # The number of rows in the full A that are not just guard rows.
        self.num_var_row = num_var_row
            
        if active_row == None:
            # If this is the very first node being created. Find the best solution.
            self.col_for_row_LC_full, self.row_for_col_LC_full, self.gain_full, self.u, self.v = assign2DByCol(A)
            
            # If a feasible solution was found.
            if self.gain_full != -1:
                self.active_row = 0
                self.forbidden_active_col = np.zeros(num_col, dtype=bool)
                self.forbidden_active_col[self.col_for_row_LC_full[0]] = True
        else:
            # If this is a node being split.
            self.col_for_row_LC_full, self.row_for_col_LC_full, self.gain_full, self.u, self.v = ShortestPathUpdate(A, active_row, forbidden_active_cols, col_for_row_init, row_for_col_init, col_to_scan, u_init, v_init)
            if self.gain_full != -1:
                self.active_row = active_row
                self.forbidden_active_col = forbidden_active_cols
                self.forbidden_active_col[self.col_for_row_LC_full[active_row]] = True
    
    def split(self, split_list: BinaryHeap) -> None:
        """ This splits the problem into a set of subproblems and puts the subproblem solutions into the BinaryHeap
            split_list.

        Args:
            split_list (BinaryHeap): The binary heap.
        """
        
        _, num_col = self.A.shape

        # Basically, it is all columns that have not been assigned in one of the subproblems.
        col_to_scan = self.col_for_row_LC_full[self.active_row:].copy()
                       
        # The loop ends at num_var_row, because we are not going to allow variable hypotheses to be applied to dummy rows.
        for cur_row in range(self.active_row, self.num_var_row):
            # forbiddenColumns contains a 1 for every column that one is not allowed to assign to cur_row.
            if cur_row == self.active_row:
                forbiddenColumns = self.forbidden_active_col.copy()
            else:
                forbiddenColumns = np.zeros(num_col, dtype=bool)
                forbiddenColumns[self.col_for_row_LC_full[cur_row]] = True
            
            # Get rid of the current assignment.
            row_for_col_init = self.row_for_col_LC_full.copy()
            col_for_row_init = self.col_for_row_LC_full.copy()
            row_for_col_init[col_for_row_init[cur_row]] = -1
            col_for_row_init[cur_row] = -1;                
            
            splitHyp = MurtyData(self.A,
                                 self.num_var_row,
                                 cur_row,
                                 forbiddenColumns,
                                 col_for_row_init,
                                 row_for_col_init,
                                 col_to_scan,
                                 self.u.copy(),
                                 self.v.copy())

            # If a valid assignment was produced.
            if splitHyp.gain_full != -1:
                split_list.insert(splitHyp,np.array([]))
            else:
                del splitHyp

            # Remove the current assigned column from the list of columns that can be scanned.
            sel = col_to_scan == self.col_for_row_LC_full[cur_row]
            col_to_scan = np.delete(col_to_scan, sel)
        
        
    def __lt__(self, data: "MurtyData") -> bool:
        """Less than comparison
        """
        if type(data) == MurtyData:
            return self.gain_full < data.gain_full
        else:
            return self.gain_full < data
      
    def __gt__(self, data: "MurtyData") -> bool:
        """ Greater than comparison
        """
        if type(data) == MurtyData:
            return self.gain_full > data.gain_full
        else:
            return self.gain_full > data
    
    def __le__(self, data: "MurtyData") -> bool:
        """ Less than or equal comparison
        """
        if type(data) == MurtyData:
            return self.gain_full <= data.gain_full
        else:
            return self.gain_full <= data
    
    def __ge__(self, data: "MurtyData") -> bool:
        """ Greater than or equal comparison
        """
        if type(data) == MurtyData:
            return self.gain_full >= data.gain_full
        else:
            return self.gain_full >= data
    
    def __ne__(self, data: "MurtyData") -> bool:
        """ Not equal comparison
        """
        if type(data) == MurtyData:
            return self.gain_full != data.gain_full
        else:
            return self.gain_full != data
    
    def __eq__(self, data: "MurtyData") -> bool:
        """ Equal comparison
        """
        if type(data) == MurtyData:
            return self.gain_full == data.gain_full
        else:
            return self.gain_full == data
      
    def __str__(self):
        print("Data with col4rowLC: ")
        print(self.col_for_row_LC_full)
        print("and gain: ")
        print(self.gain_full)


def ShortestPathUpdate(C: np.ndarray, active_row: np.ndarray, forbidden_active_cols: np.ndarray, col_for_row: np.ndarray,
                       row_for_col: np.ndarray, col_to_scan: np.ndarray, u: np.ndarray, v: np.ndarray) -> \
                           Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """SHORTESTPATHUPDATE Update a partial assignment with the shortest path algorithm, inheriting the dual variables.
       This algorithm is based on [1].
       
       REFERENCES:
       M. L. Miller, H. S. Stone, and J. Cox, Ingemar, "Optimizing Murty's ranked
       assignment method," IEEE Transactions on Aerospace and Electronic Systems,
       vol. 33, no. 3, pp. 851-862, Jul. 1997.
        
       October 2013 David F. Crouse, Naval Research Laboratory, Washington D.C.
       
       
    """
    ## Returned values ##
    # col_for_row
    # row_for_col
    gain = -1
    # u 
    # v
    ## Returned values
    num_row, num_col = C.shape
    num_col_to_scan = len(col_to_scan)
    
    # Initially, none of the rows and columns have been scanned. This will contain a 0 in every row that has been scanned.
    scanned_rows = np.ones(num_row)*(-1)
    # This will contain a 0 in every column that has been scanned.
    scanned_col = np.ones(num_col)*(-1)
    
    sink = -1
    pred = np.ones(num_col, dtype=int)*(-1)
    delta = 0
    cur_row = active_row
    shortest_path_cost = np.ones(num_col)*np.inf
    
    while sink == -1:     
        # Mark the current row as having been visited.
        scanned_rows[cur_row] = 0
        
        # Scan all of the columns that have not already been scanned.
        min_val = np.inf
        for cur_col_scan in range(num_col_to_scan):
            cur_col = col_to_scan[cur_col_scan]
            if cur_row == active_row and forbidden_active_cols[cur_col] == True:
                # Do not scan forbidden columns.
                continue
            
            reduced_cost = delta + C[cur_row, cur_col] - u[cur_row] - v[cur_col]
            if reduced_cost < shortest_path_cost[cur_col]:
                pred[cur_col] = cur_row
                shortest_path_cost[cur_col] = reduced_cost
            
            # Find the minimum unassigned column that was scanned.
            if shortest_path_cost[cur_col] < min_val:
                min_val = shortest_path_cost[cur_col]
                closest_col_scan=cur_col_scan
                
        if np.isinf(min_val):
           # If the minimum cost column is not finite, then the problem is not feasible.
            gain = -1
            return np.array([]), np.array([]), gain, np.array([]), np.array([]) 
        
        closest_col = col_to_scan[closest_col_scan]
        
        # Add the column to the list of scanned columns and delete it from the list of columns to scan.
        scanned_col[closest_col] = 0
        num_col_to_scan = num_col_to_scan - 1
        col_to_scan = np.delete(col_to_scan, closest_col_scan)
        
        delta = shortest_path_cost[closest_col]
        
        # If we have reached an unassigned row.
        if row_for_col[closest_col] == -1:
            sink = closest_col
        else:
            cur_row = row_for_col[closest_col]
    
    ##### Dual Update Step #####
    # Update the first row in the augmenting path.
    u[active_row] = u[active_row] + delta
    # Update the rest of the rows in the agumenting path.
    sel = scanned_rows != -1
    sel[active_row] = False
    u[sel] = u[sel] + delta - shortest_path_cost[col_for_row[sel]]
    
    # Update the scanned columns in the augmenting path.
    sel = scanned_col != -1
    v[sel] = v[sel] - delta + shortest_path_cost[sel]

    ##### Augmentation #####       
    # We have to remove node k from those that must be assigned.
    j = sink
    while 1:
        i = pred[j]
        row_for_col[j] = i
        h = col_for_row[i]
        col_for_row[i] = j
        j = h
        if i == active_row:
            break
    
    # Calculate the gain that should be returned. Because the duality gap is zero, the gain can be
    # most easily obtained from the dual cost function.    
    gain = 0
    for cur_row in range(num_row):
        gain = gain + C[cur_row, col_for_row[cur_row]]
    
    return col_for_row, row_for_col, gain, u, v


def assign2DByCol(C: np.ndarray, maximize: bool=False) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """ Solve the two-dimensional assignment problem with a rectangular cost matrix C, scanning column-wise.
    
    Args:
        C (np.ndarray): A [num_row X num_col] cost matrix that does not contain any NaNs and where the largest
                        finite element minus the smallest element is a finite quantity (does not overflow)
                        when performing minimization and where the smallest finite element minus the largest
                        element is finite when performing maximization. Forbidden assignments can be given
                        costs of +Inf for minimization and -Inf for maximization.
        maximize (bool, optional): If true, the minimization problem is transformed into a maximization problem.
                                   The default if this parameter is omitted is false. Defaults to False.

    Returns:
        col_for_row (np.ndarray): A [num_row] vector where the entry in each element is an assignment of the
                                  element in that row to a column. -1 entries signify unassigned rows.
        row_for_col (np.ndarray): A [num_col] vector where the entry in each element is an assignment of the
                                  element in that column to a row. -1 entries signify unassigned columns.
        gain (float): The sum of the values of the assigned elements in C.
        u (np.ndarray): The dual variable for the rows.
        v (np.ndarray): The dual variable for the columns.
        
    If the number of rows is <= the number of columns, then every row is
    assigned to one column; otherwise every column is assigned to one row. The
    assignment minimizes the sum of the assigned elements (the gain).
    During minimization, assignments can be forbidden by placing Inf in
    elements. During maximization, assignment can be forbidden by placing -Inf
    in elements. The cost matrix can not contain any -Inf elements during
    minimization nor any +Inf elements during mazimization to try to force an
    assignment. If no complete assignment can be made with finite cost,
    then col_for_row and row_for_col are empty and gain is set to -1.
    
    The algorithm is described in detail in [1] and [2].
    
    REFERENCES:
    [1] D. F. Crouse, "On implementing 2D rectangular assignment algorithms,"
        IEEE Transactions on Aerospace and Electronic Systems, accepted 2016.
    [2] D. F. Crouse, "Advances in displaying uncertain estimates of multiple
        targets," in Proceedings of SPIE: Signal Processing, Sensor Fusion,
        and Target Recognition XXII, vol. 8745, Baltimore, MD, Apr. 2013.
    
    October 2013 David F. Crouse, Naval Research Laboratory, Washington D.C.
    (UNCLASSIFIED) DISTRIBUTION STATEMENT A. Approved for public release.
    """
    
    num_row, num_col = C.shape
    
    # The cost matrix must have all non-negative elements for the assignment
    # algorithm to work. This forces all of the elements to be positive. The
    # delta is added back in when computing the gain in the end.
    if maximize == True:
        C_delta=np.max(C)
        C = -C + C_delta
    else:
        C_delta = np.min(C)
        C = C - C_delta
    
    did_flip = False
    if num_row > num_col:
        C = C.T
        temp = num_row
        num_row = num_col
        num_col = temp
        did_flip = True

    # These store the assignment as it is made.
    col_for_row = np.ones(num_row, dtype=int)*(-1)
    row_for_col = np.ones(num_col, dtype=int)*(-1)
    u = np.zeros(num_row) # The dual variable for the rows
    v = np.zeros(num_col) # The dual variable for the columns.
    
    # Initially, none of the rows are assigned.
    for cur_unass_row in range(num_row):        
        # This finds the shortest augmenting path starting at k and returns
        # the last node in the path.
        sink, pred, u, v = ShortestPath(cur_unass_row, u, v, C, col_for_row, row_for_col)
        
        # If the problem is infeasible, mark it as such and return.
        if sink == -1:
            col_for_row = np.array([])
            row_for_col = np.array([])
            gain = -1
            return col_for_row, row_for_col, gain, u, v
        
        # We have to remove node k from those that must be assigned.
        j = sink
        while 1:
            i = pred[j]
            row_for_col[j] = i
            h = col_for_row[i]
            col_for_row[i] = j
            j = h
           
            if i == cur_unass_row:
                break
    
    # Calculate the gain that should be returned.
    gain = 0
    for cur_row in range(num_row):
        gain = gain + C[cur_row, col_for_row[cur_row]]
    # Adjust the gain for the initial offset of the cost matrix.
    if maximize:
        gain = -gain + C_delta*num_row
    else:
        gain = gain + C_delta*num_row

    if did_flip:
        temp = row_for_col
        row_for_col = col_for_row
        col_for_row = temp
        temp = u
        u = v
        v = temp
        
    return col_for_row, row_for_col, gain, u, v


def ShortestPath(cur_unass_row: np.ndarray, u: np.ndarray, v: np.ndarray, C: np.ndarray, col_for_row: np.ndarray, row_for_col: np.ndarray) -> \
        Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """_summary_
    """
    # This assumes that unassigned columns go from 1:num_unassigned
    num_row, num_col = C.shape
    pred = np.ones(num_col, dtype=int)*(-1)
    
    # Initially, none of the rows and columns have been scanned. This will store a 1 in every row that has been scanned.
    scanned_rows = np.ones(num_row, dtype=int)*(-1)
    
    # This will store a 1 in every column that has been scanned.
    scanned_col = np.ones(num_col, dtype=int)*(-1)
    col_to_scan = np.arange(num_col, dtype=int) # Columns left to scan.
    num_col_to_scan = num_col
    
    sink = -1
    delta = 0
    cur_row = cur_unass_row
    shortest_path_cost = np.ones(num_col, dtype=int)*np.inf
    
    while sink == -1:        
        # Mark the current row as having been visited.
        scanned_rows[cur_row] = 0
        
        # Scan all of the columns that have not already been scanned.
        minVal = np.inf
        for cur_col_scan in range(num_col_to_scan):
            cur_col = col_to_scan[cur_col_scan]
            
            reduced_cost = delta + C[cur_row, cur_col] - u[cur_row] - v[cur_col]
            if reduced_cost < shortest_path_cost[cur_col]:
                pred[cur_col] = cur_row
                shortest_path_cost[cur_col] = reduced_cost
            
            # Find the minimum unassigned column that was scanned.
            if shortest_path_cost[cur_col] < minVal:
                minVal = shortest_path_cost[cur_col]
                closest_col_scan = cur_col_scan
                
        if np.isinf(minVal):
           # If the minimum cost column is not finite, then the problem is not feasible.
           sink = -1
           return sink, pred, u, v
        
        closest_col = col_to_scan[closest_col_scan]
        
        # Add the column to the list of scanned columns and delete it from the list of columns to scan.
        scanned_col[closest_col] = 0
        num_col_to_scan = num_col_to_scan-1
        col_to_scan = np.delete(col_to_scan, closest_col_scan)
        
        delta = shortest_path_cost[closest_col]
        
        # If we have reached an unassigned row.
        if row_for_col[closest_col] == -1:
            sink = closest_col
        else:
            cur_row = row_for_col[closest_col]
    
    ##### Dual Update Step #####
    # Update the first row in the augmenting path.
    u[cur_unass_row] = u[cur_unass_row] + delta
    # Update the rest of the rows in the agumenting path.
    sel = scanned_rows != -1
    sel[cur_unass_row] = False
    u[sel] = u[sel] + delta - shortest_path_cost[col_for_row[sel]]
    # Update the scanned columns in the augmenting path.
    sel = scanned_col != -1
    v[sel] = v[sel] - delta + shortest_path_cost[sel]
    
    return sink, pred, u, v






# LICENSE:

# The source code is in the public domain and not licensed or under
# copyright. The information and software may be used freely by the public.
# As required by 17 U.S.C. 403, third parties producing copyrighted works
# consisting predominantly of the material produced by U.S. government
# agencies must provide notice with such work(s) identifying the U.S.
# Government material incorporated and stating that such material is not
# subject to copyright protection.

# Derived works shall not identify themselves in a manner that implies an
# endorsement by or an affiliation with the Naval Research Laboratory.

# RECIPIENT BEARS ALL RISK RELATING TO QUALITY AND PERFORMANCE OF THE
# SOFTWARE AND ANY RELATED MATERIALS, AND AGREES TO INDEMNIFY THE NAVAL
# RESEARCH LABORATORY FOR ALL THIRD-PARTY CLAIMS RESULTING FROM THE ACTIONS
# OF RECIPIENT IN THE USE OF THE SOFTWARE.