import numpy as np
'''
Homework5: Principal Component Analysis

Helper functions
----------------
In this assignment, you may want to use following helper functions:
- np.linalg.svd(): compute the singular value decomposition on a given matrix. 
- np.dot(): matrices multiplication operation.
- np.mean(): compute the mean value on a given matrix.
- np.ones(): generate a all '1' matrix with a given shape.
- np.transpose(): matrix transpose operation.
- np.linalg.norm(): compute the norm value of a matrix.

'''

class PCA():

	def __init__(self, X, n_components):
		'''
		Args:
			X: The data matrix of shape [n_samples, n_features].
			n_components: The number of principal components. A scaler number.
		'''

		self.n_components = n_components
		self.X = X
		self.Up, self.Xp = self._do_pca()

	
	def _do_pca(self):
		'''
		To do PCA decomposition.
		Returns:
			Up: Principal components (transform matrix) of shape [n_features, n_components].
			Xp: The reduced data matrix after PCA of shape [n_samples, n_components].
		'''
		### YOUR CODE HERE
		# Step 1: Center the data by subtracting the mean
		n_samples = self.X.shape[0]
		mean = np.mean(self.X, axis=0)
		X_centered = self.X - mean
		
		# Step 2: Compute SVD of the centered data matrix
		# X_centered = U * Sigma * V^T
		U, Sigma, VT = np.linalg.svd(X_centered, full_matrices=False)
		
		# Step 3: Extract the first n_components columns of V as principal components
		# V is the transpose of VT, so we take the first n_components rows of VT and transpose
		Up = VT[:self.n_components, :].T  # Shape: [n_features, n_components]
		
		# Step 4: Project the centered data onto the principal components
		Xp = X_centered @ Up  # Shape: [n_samples, n_components]
		
		# Store the mean for reconstruction
		self.mean = mean
		
		return Up, Xp
		### END YOUR CODE

	def get_reduced(self, X=None):
		'''
		To return the reduced data matrix.
		Args:
			X: The data matrix with shape [n_any, n_features] or None. 
			   If None, return reduced training X.
		Returns:
			Xp: The reduced data matrix of shape [n_any, n_components].
		'''
		if X is None:
			return self.Xp
		else:
			return X@self.Up

	def reconstruction(self, Xp):
		'''
		To reconstruct reduced data given principal components Up.

		Args:
		Xp: The reduced data matrix after PCA of shape [n_samples, n_components].

		Return:
		X_re: The reconstructed matrix of shape [n_samples, n_features].
		'''
		### YOUR CODE HERE
		# Reconstruct by projecting back: X_re = Xp * Up^T + mean
		X_re = Xp @ self.Up.T + self.mean
		return X_re
		### END YOUR CODE


def reconstruct_error(A, B):
	'''
	To compute the reconstruction error.

	Args: 
	A & B: Two matrices needed to be compared with. Should be of same shape.

	Return: 
	error: the Frobenius norm's square of the matrix A-B. A scaler number.
	'''
	### YOUR CODE HERE
	# Compute Frobenius norm squared: ||A - B||_F^2
	diff = A - B
	error = np.linalg.norm(diff, 'fro') ** 2
	return error
	### END YOUR CODE

