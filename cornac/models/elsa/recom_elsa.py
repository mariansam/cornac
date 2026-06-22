from typing import cast
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from cornac.data import Dataset

from ..recommender import Recommender

class ELSA(Recommender):
    """Scalable Linear Shallow Autoencoder for Collaborative Filtering"""

    def __init__(
        self,
        name="ELSA",
        trainable=True,
        verbose=False,
        factors=16,
        epochs=5,
        batch_size=32,
        positive_threshold=4.0,
        device=None,
        # TODO lr
    ):
        Recommender.__init__(self, name=name, trainable=trainable, verbose=verbose)

        self.factors = factors
        self.epochs = epochs
        self.batch_size = batch_size
        self.positive_threshold = positive_threshold
        self.device = device

    X: csr_matrix
    """user-item interaction matrix"""

    A: npt.NDArray[np.float32]
    """item embeddings"""

    def fit(self, train_set: Dataset, val_set=None):
        """Fit the model to observations.

        Parameters
        ----------
        train_set: :obj:`cornac.data.Dataset`, required
            User-Item preference data as well as additional modalities.

        val_set: :obj:`cornac.data.Dataset`, optional, default: None
            User-Item preference data for model selection purposes (e.g., early stopping).

        Returns
        -------
        self : object
        """
        # FIXME this shouldn't be here
        if self.is_fitted:
            print("Model is already fitted. Skipping fit.")
            return self

        Recommender.fit(self, train_set, val_set)

        from elsa import ELSA as ELSAModel
        from torch import Tensor, nn

        # Binarize: values >= threshold become 1, else 0
        X = cast(csr_matrix, train_set.matrix.copy())
        X.data = (X.data >= self.positive_threshold).astype(np.float32)
        X.eliminate_zeros()

        self.X = X

        print('creating elsa model')
        self.model = ELSAModel(
            n_items=train_set.num_items,
            n_dims=self.factors,
            device=self.device,
        )

        print('fitting elsa model')
        print('  shape', self.X.shape)
        print('  nnz', self.X.nnz)
        print('  size', self.X.size)
        print('  num_ratings', train_set.num_ratings)
        print('  unique values', np.unique(self.X.data))
        self.model.fit(
            self.X,
            epochs=self.epochs,
            batch_size=self.batch_size,
        )

        print('getting item embeddings')
        embeddings_tensor = cast(Tensor, self.model.get_items_embeddings())
        print('item embeddings shape:', embeddings_tensor.shape)

        print('normalizing item embeddings')
        self.A = nn.functional.normalize(embeddings_tensor, dim=-1).cpu().numpy().astype(np.float32)

        print('item embeddings shape:', self.A.shape)
        return self

    def score(self, user_idx: int, item_idx=None) -> npt.NDArray[np.float32]:
        user_vector = cast(csr_matrix, self.X[user_idx, :])
        print(type(user_vector), user_vector.shape)
        user_prediction = cast(npt.NDArray[np.float32], ((user_vector @ self.A) @ self.A.T) - user_vector)
        print(type(user_prediction), user_prediction)
        return user_prediction

    def score_from_vector(self, user_row_vector: Sequence[float] | np.ndarray | csr_matrix) -> npt.NDArray[np.float32]:
        if isinstance(user_row_vector, Sequence):
            user_vector = np.array(user_row_vector, dtype=np.float32)
        else:
            user_vector = user_row_vector

        user_prediction = cast(npt.NDArray[np.float32], ((user_vector @ self.A) @ self.A.T) - user_vector)
        print(type(user_prediction), user_prediction)
        return user_prediction
