from other.ab import array_ as ar
import numpy as np
import multiprocessing
import os


def mapper(row_index, row):
    """Simulates the mapper: emits key-value pairs for a row."""
    results = []
    for j in range(len(row)):
        key = j  # Column index as key
        value = (row[j], 1,row_index)  # (Value, Count, row_index) as value
        results.append((key, value))
    return results

def reducer(items):
    """Simulates the reducer: aggregates values for a key."""
    total_sum = sum(val * cnt for val, cnt,row_index in items)
    total_count = sum(cnt for _, cnt,row_index in items)
    row_indexes=list(set(row_index for _,_,row_index in items))
    average = total_sum / total_count if total_count > 0 else 0
    return average,row_indexes

def simulate_mapreduce(matrix):
    try:
        """Simulates the MapReduce process."""
        with multiprocessing.Pool(processes=os.cpu_count()) as pool:
            mapped_results = pool.starmap(mapper, [(i, row) for i, row in enumerate(matrix)]) #send row index to mapper
            # Flatten the list of lists
            flattened_mapped_results = [item for sublist in mapped_results for item in sublist]
    except:
        return ar(matrix)
        # Group by key (column index)
        grouped_results = {}
        for key, value in flattened_mapped_results:
            grouped_results.setdefault(key, []).append(value)

        # Reduce
        reduced_results = {key: reducer(values) for key, values in grouped_results.items()}
        return reduced_results


def create_example_matrix(rows, cols):
    """Creates a sample matrix for demonstration."""
    return np.random.rand(rows, cols)

def read_matrix_from_file(filename):
    """Reads matrix from file."""
    try:
        matrix = []
        with open(filename, 'r') as f:
            for line in f:
                try:
                    row = np.fromstring(line.strip(), sep=' ')
                    if len(row) > 0:  # Check if the row has at least one element
                        matrix.append(row)
                except ValueError:
                    print(f"Skipping invalid line: {line.strip()}")
        return np.array(matrix) if matrix else np.array([])  # Return empty array if file is empty
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return np.array([])
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return np.array([])


# if __name__ == '__main__': # This is the crucial part
#     freeze_support() # Call freeze_support() if running on Windows
#     # Example usage (creating a random matrix):
# rows = 1000
# cols = 4
# example_matrix = create_example_matrix(rows, cols)
# reduced_results = simulate_mapreduce(example_matrix)
#
# print("Results for random generated matrix:")
# for key, (average,row_indexes) in reduced_results.items():
#     print(f"Column {key}: Average = {average} row indexes are {row_indexes}")
#
# # Example usage (reading from a file):
# filename = "matrix.txt"  # Replace with your file name
# matrix_from_file = read_matrix_from_file(filename)
#
# if matrix_from_file.size > 0:
#     reduced_results_file = simulate_mapreduce(matrix_from_file)
#     print("\nResults from file:")
#     for key, (average,row_indexes) in reduced_results_file.items():
#         print(f"Column {key}: Average = {average} row indexes are {row_indexes}")
# elif filename !="matrix.txt":
#     print("No matrix loaded from file. Using generated matrix")
# else:
#     print("No matrix loaded from file. Please create matrix.txt file")
