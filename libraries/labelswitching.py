import numpy as np
import torch
import torch.nn as nn

from libraries.functions import compute_imbalance_ratio
from libraries.ML_models import MLPClassifierTorch, LogisticRegressionTorch
from libraries.ML_models import CalibratedBooster
from libraries.ML_models import MLPBayesSwitch

import random
from imblearn.over_sampling import SMOTE

from libraries.optimizers import LBFGSScipy, train_model
from libraries.optimizers import LOSS_FUNCTIONS

from libraries.optimizers import (weighted_mse_loss,
#                                  weighted_kl_loss,
#                                  weighted_bce_loss,
#                                  weighted_bce_logit_loss,
#                                  f1_loss,
)


TORCH_DTYPE = torch.float32
NUMPY_DTYPE = np.float32
eps=np.finfo(float).eps

def label_switching(y, w=None, alphasw=0.0, betasw=0.0):
    """
    Perform label switching with optional weight adjustment for sample-level weights.

    Parameters:
    - y: Original labels (numpy array with values -1 and +1).
    - w: Class weights (list or numpy array of size 2, [majority_weight, minority_weight]).
         If None, weights are initialized to [1.0, 1.0].
    - alphasw: Label switching rate from Majority to Minority class.
    - betasw: Label switching rate from Minority to Majority class.

    Returns:
    - ysw: Labels after switching.
    - wsw: Updated sample weights after switching.
    """
    # Initialize class weights if not provided
    if w is None:
        w = np.array([1.0, 1.0])  # [majority_class_weight, minority_class_weight]

    # Copy original labels
    ysw = np.copy(y)

    # Initialize sample weights based on the original labels
    wsw = np.where(y == -1, w[0], w[1])

    # Find indices of each class
    idx1 = np.where(y == +1)[0]  # Minority class
    l1 = len(idx1)
    bet_1 = int(round(l1 * betasw))  # Number of switches from Minority to Majority
    bet_1 = min(bet_1, l1)  # Ensure bet_1 <= l1
    if bet_1 > 0:
        idx1_sw = np.random.choice(idx1, bet_1, replace=False)
        # Perform label switching for the minority class
        ysw[idx1_sw] = -1
        wsw[idx1_sw] = w[0]  # Update weights to majority class weight

    idx0 = np.where(y == -1)[0]  # Majority class
    l0 = len(idx0)
    alph_0 = int(round(l0 * alphasw))  # Number of switches from Majority to Minority
    alph_0 = min(alph_0, l0)  # Ensure alph_0 <= l0
    if alph_0 > 0:
        idx0_sw = np.random.choice(idx0, alph_0, replace=False)
        # Perform label switching for the majority class
        ysw[idx0_sw] = +1
        wsw[idx0_sw] = w[1]  # Update weights to minority class weight

    return ysw, wsw


def compute_weights(targets_train, RI_C=1.0, Q_P=1.0, mode="normal", device=None):
    """
    Computes weights for training samples based on the desired cost Rebalance intensity (RI_C)
    and the imbalance ratio (Q_P).

    Args:
        targets_train (np.ndarray): Array of training targets (-1 or 1).
        RI_C (float): Desired cost Rebalance intensity. Defaults to 1 (no explicit rebalancing).
            - If float (>= 1):
                - If mode is "proportional_minority": Weight of the positive class (assumed minority if Q_P > 1) is RI_C (capped at Q_P).
                - If mode is "proportional_majority_reverse": Weight of the negative class is 1/RI_C (capped at 1/Q_P).
        Q_P (float): Imbalance ratio (number of majority class samples / number of minority class samples). Defaults to 1.
        mode (str): Mode of rebalancing. Defaults to 'proportional_minority'.
            - 'normal': Weights the minority class (positive if Q_P > 1) by RI_C.
            - 'reverse': Weights the majority class (negative if Q_P > 1) by 1/RI_C.

        device : torch.device or None
            Target device for the output tensor.

    Returns
    -------
    torch.Tensor
        Sample weights using the project-wide torch dtype.
    """
    if torch.is_tensor(targets_train):
        targets_np = targets_train.detach().cpu().numpy()
    else:
        targets_np = np.asarray(targets_train)

    weights = np.ones_like(targets_np, dtype=NUMPY_DTYPE)

    if RI_C >= 1:
        if mode == "normal":
            weights[targets_np > 0] = min(RI_C, Q_P)
        elif mode == "reverse":
            weights[targets_np <= 0] = 1.0 / min(RI_C, Q_P)

    return torch.as_tensor(weights, dtype=TORCH_DTYPE, device=device)

# Base class to handle common initialization logic
class BaseAsymmetricMLP(nn.Module):
    def __init__(self, input_size, hidden_size, alpha, beta, activation_fn=torch.tanh):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.activation_fn = activation_fn

    def init_weights(self):
        """
        Applies Xavier uniform initialization to weights.
        """
        def weight_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                # Bias remains with PyTorch default random initialization
        self.apply(weight_init)

class AsymmetricMLP(BaseAsymmetricMLP):
    def __init__(self, input_size, hidden_size, alpha, beta, dropout_prob=0.0, activation_fn=torch.tanh, output_act=1, dtype=TORCH_DTYPE):
        super().__init__(input_size, hidden_size, alpha, beta, activation_fn)
        
        # We use Sequential to exactly match the structure and initialization order of Program 1
        self.hidden0 = nn.Sequential(
            nn.Linear(input_size, hidden_size)
        )
        
        # We define 'out' immediately after 'hidden0' to match the PRNG sequence
        self.out = nn.Sequential(
            nn.Linear(hidden_size, 1)
        )
        
        # Define dropout separately (it doesn't use random numbers during init, 
        # but we place it here to not interfere with the layer registration order)
        self.dropout = nn.Dropout(dropout_prob)

        # Apply weight initialization
        self.init_weights()

        # Match precision
        self.model_dtype = dtype
        self.to(self.model_dtype)
        self.output_act = output_act

    def forward(self, x):
        x = x.to(self.model_dtype)
        
        # Matches Program 1: tanh(hidden0(x))
        o = self.activation_fn(self.hidden0(x))
        o = self.dropout(o)
        z = self.out(o)

        if self.output_act == 1:
            return torch.where(
                z < 0,
                torch.tanh(z) * (1 - 2 * self.alpha),
                torch.tanh(z) * (1 - 2 * self.beta),
            )
        elif self.output_act == 2:
            return torch.where(
                z < 0,
                torch.tanh(z / (1 - 2 * self.alpha)) * (1 - 2 * self.alpha),
                torch.tanh(z / (1 - 2 * self.beta)) * (1 - 2 * self.beta),
            )
        else:
            raise ValueError("Invalid output_mode. Choose 1 or 2.")
        
def identity(x):
    """
    Identity function: returns input unchanged.
    Used as fallback activation when no transformation is needed.
    """
    return x

# Mapping for activation functions
ACTIVATION_FUNCTIONS = {
    "relu": torch.relu,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    None: identity,
}

class LSEnsemble(nn.Module):
    def __init__(self, hidden_size, num_experts, alpha=0, beta=0, QC=1,
                 Q_RB_C=1, Q_RB_S=1, n_epoch=1, n_batch=1, mode='random',
                 input_size=None, drop_out=0, base_learner='FAMLP',
                 activation_fn="tanh", output_act=1, optim='lbfgs',
                 loss_fn='MSE', base_learner_params=None,
                 calibration_method=None, dtype=TORCH_DTYPE):
        """
        Initialize the Label Switching Ensemble (LSEnsemble) model.

        This class implements an ensemble of experts with asymmetric label switching
        controlled by alpha and beta. It supports both neural network-based experts
        (FAMLP, AMLP, Parzen, LogRegTorch) and calibrated boosting models.

        Parameters
        ----------
        hidden_size : int
            Number of neurons in the hidden layer (used by MLP-based experts).
        num_experts : int
            Number of individual experts (models) in the ensemble.
        alpha : float, optional
            Switching factor from majority to minority class (default: 0).
        beta : float, optional
            Switching factor from minority to majority class (default: 0).
        QC : float or None, optional
            Cost ratio (C10 - C00) / (C01 - C11). If None, defaults to 1.0 (default: 1).
        Q_RB_C : float, optional
            Classification-oriented rebalancing cost factor (default: 1).
        Q_RB_S : float, optional
            Rebalancing factor for neutral population (SMOTE-like) (default: 1).
        n_epoch : int, optional
            Number of training epochs (mainly for neural experts) (default: 1).
        n_batch : int, optional
            Batch size during training (mainly for neural experts) (default: 1).
        mode : str, optional
            Sampling/initialization mode for experts.
            Common values: 'random', 'representative', 'class_equitative' (default: 'random').
        input_size : int or None, optional
            Input feature dimensionality. If provided, experts are initialized immediately
            (default: None).
        drop_out : float, optional
            Dropout probability for hidden layers in MLP-based experts (default: 0).
        base_learner : str, optional
            Type of base learner for each expert (default: 'FAMLP').
            Supported options:
                - 'FAMLP'             : Full Asymmetric MLP
                - 'AMLP'              : Asymmetric MLP
                - 'Parzen'            : Bayesian MLP with Parzen windows
                - 'LogReg'            : Torch-based Logistic Regression
                - 'CalibratedBooster' : Calibrated tree/linear booster wrapper
        activation_fn : str, optional
            Activation function for hidden layers (MLP experts only).
            Common choices: 'tanh', 'relu', 'sigmoid' (default: 'tanh').
        output_act : int, optional
            Output activation/compression variant (mainly for MLP experts).
            Options:
                - 0: Linear (simple compressor)
                - 1: Customized tanh-based compression
                - 2: Scaled tanh variant
            (default: 1)
        optim : str, optional
            Optimizer for neural base learners (default: 'lbfgs').
        loss_fn : str, optional
            Loss function for training. Common options:
                - 'MSE'  : Mean Squared Error
                - 'KL'   : Kullback-Leibler Divergence
                - 'BCE'  : Binary Cross-Entropy
                - 'F1'   : F1-based loss
            (default: 'MSE')
        base_learner_params : dict or None, optional
            Additional keyword arguments passed to the base learner constructor.
            Especially useful when base_learner='CalibratedBooster' to set:
                model_type ('lgbm', 'xgb', 'cat', 'rf', 'logreg'),
                task ('regression' or 'classification'),
                learning_rate, n_estimators, max_depth, etc.
            (default: None)
        calibration_method : str or None, optional
            Calibration strategy when using CalibratedBooster.
            Common values: None, 'isotonic', 'sigmoid' (default: None).

        Notes
        -----
        - When base_learner='CalibratedBooster', MLP-specific parameters
          (hidden_size, drop_out, activation_fn, optim, loss_fn, n_batch,
          n_epoch, mode) are ignored. A warning is issued if non-default values
          are provided for these parameters.
        - Use base_learner_params to fully customize the underlying booster model.
        """
        super(LSEnsemble, self).__init__()

        self.dtype = dtype

        self.num_experts = num_experts
        self.alpha = alpha
        self.beta = beta
        self.drop_out = drop_out

        self.Q_RB_C = Q_RB_C
        self.Q_RB_S = Q_RB_S

        # Compute default cost ratio if QC was not provided
        if QC is None:
            C10 = 1.0  # False Positive
            C00 = 0.0  # True Negative
            C01 = 1.0  # False Negative
            C11 = 0.0  # True Positive
            self.QC = float(C10 - C00) / float(C01 - C11)
        else:
            self.QC = QC

        self.n_epoch = n_epoch
        self.n_batch = n_batch
        self.mode = mode
        self.base_learner = base_learner
        self.hidden_size = hidden_size

        # Convert activation string to callable function
        if activation_fn not in ACTIVATION_FUNCTIONS:
            raise ValueError(
                f"Invalid activation function '{activation_fn}'. "
                f"Available options: {list(ACTIVATION_FUNCTIONS.keys())}"
            )
        self.activation_fn = ACTIVATION_FUNCTIONS[activation_fn]

        self.optim = optim
        self.loss_fn_e = LOSS_FUNCTIONS.get(loss_fn, weighted_mse_loss)
        self.output_mode = output_act

        # Flexible configuration for different base learners
        self.base_learner_params = base_learner_params if base_learner_params is not None else {}
        self.calibration_method = calibration_method

        # Initialize experts immediately if input_size is known
        if input_size is not None:
            self.initialize_experts(input_size)

    def initialize_experts(self, input_size):
        """
        Initialize the list of expert models based on the selected base_learner type.

        This method creates `num_experts` instances of the chosen base learner,
        passing appropriate parameters (alpha, beta, hidden_size, etc.) depending
        on the learner type.

        When base_learner is 'CalibratedBooster', most MLP-specific parameters
        (hidden_size, drop_out, activation_fn, optim, loss_fn, n_batch, n_epoch, mode)
        are ignored. A warning is printed if non-default values are detected for these.

        Parameters
        ----------
        input_size : int
            Dimensionality of the input features (number of columns in X).

        Notes
        -----
        - Experts are stored in self.experts as an nn.ModuleList.
        - For 'CalibratedBooster', all additional configuration must be passed
          via self.base_learner_params (model_type, task, learning_rate, etc.).
        - Alpha and beta are always passed to support asymmetric output compression.
        """
        if self.base_learner == 'AMLP':
            self.experts = nn.ModuleList([
                MLPClassifierTorch(
                    input_dim=input_size,
                    hidden_layer_sizes=(self.hidden_size,),
                    activation=self.activation_fn.__name__,
                    alpha=self.alpha,
                    beta=self.beta,
                    batch_size=self.n_batch,
                    max_iter=self.n_epoch,
                    optim=self.optim,
                ) for _ in range(self.num_experts)
            ])

        elif self.base_learner == 'LogReg':
            self.experts = nn.ModuleList([
                LogisticRegressionTorch(
                    input_dim=input_size,
                    alpha=self.alpha,
                    beta=self.beta,
                    max_iter=self.n_epoch
                ) for _ in range(self.num_experts)
            ])

        elif self.base_learner == 'CalibratedBooster':
            # Build kwargs for CalibratedBooster
            booster_kwargs = {
                'input_dim': input_size,
                'alpha': self.alpha,
                'beta': self.beta,
                'calibration_method': self.calibration_method,
            }
            # Merge user-provided parameters (model_type, task, learning_rate, etc.)
            booster_kwargs.update(self.base_learner_params)

            self.experts = nn.ModuleList([
                CalibratedBooster(**booster_kwargs)
                for _ in range(self.num_experts)
            ])

        elif self.base_learner == 'Parzen':
            self.experts = nn.ModuleList([
                MLPBayesSwitch(
                    n_epoch=self.n_epoch,
                    n_batch=self.n_batch,
                    type_batch=self.mode,
                    layers_size=[self.hidden_size],
                    drop_out=[0, self.drop_out],
                    activations=[self.activation_fn.__name__, 'mod_tanh'],
                    class_prob=[0.5, 0.5],
                    alpha=self.alpha,
                    beta=self.beta
                ) for _ in range(self.num_experts)
            ])

        else:
            # Default / fallback case: AsymmetricMLP (covers FAMLP style)
            self.experts = nn.ModuleList([
                AsymmetricMLP(
                    input_size=input_size,
                    hidden_size=self.hidden_size,
                    alpha=self.alpha,
                    beta=self.beta,
                    dropout_prob=self.drop_out,
                    activation_fn=self.activation_fn,
                    output_act=self.output_mode,
                    dtype=self.dtype
                ) for _ in range(self.num_experts)
            ])
            
            
    def generate_experts_data(self, x, y, w=None, Q_RB_S=1, RB_each_expert=True):
        """
        Generates rebalanced and augmented datasets for experts using SMOTE, while adjusting weights and applying label switching.
    
        Parameters:
        -----------
        x : torch.Tensor
            Features tensor (N_samples, N_features).
        y : torch.Tensor
            Labels tensor (N_samples,).
        w : torch.Tensor, optional
            Sample weights tensor (N_samples,). Defaults to uniform weights if not provided.
        Q_RB_S : float, optional
            Desired ratio of the majority to minority class in the rebalanced dataset. Defaults to 1 (no rebalancing).
        RB_each_expert : bool, optional
            If True, applies SMOTE separately for each expert. If False, shares the same rebalanced dataset among all experts.
    
        Workflow:
        ---------
        1. Converts input tensors `x`, `y`, and `w` to numpy arrays for SMOTE compatibility.
        2. Handles binary labels (supports both 0/1 and -1/+1 formats) and computes class proportions.
        3. Applies SMOTE to rebalance the dataset, optionally extending sample weights for synthetic data.
        4. Adjusts labels and weights for each expert based on label switching parameters `alpha` and `beta`.
        5. Converts the final datasets back to PyTorch tensors and assigns them to each expert.
    
        Notes:
        ------
        - SMOTE generates synthetic samples for the minority class to achieve the desired class ratio.
        - If `RB_each_expert` is True, each expert gets a unique rebalanced dataset; otherwise, all share the same.
        - Label switching adjusts targets (`y`) and weights (`w`) based on predefined perturbation factors (`alpha` and `beta`).
    
        """
        x_np = x.detach().cpu().numpy().astype(NUMPY_DTYPE, copy=False)
        y_np = y.detach().cpu().numpy()
        w_np = (
            w.detach().cpu().numpy().astype(NUMPY_DTYPE, copy=False)
            if w is not None
            else np.ones_like(y_np, dtype=NUMPY_DTYPE)
        )
        
        # Binary label handling
        unique_labels = np.unique(y_np)
        
        if set(unique_labels) == {0, 1}:  # Case for binary {0, 1}
            self.bin_format = 0
            y_np = np.where(y_np == 0, -1, 1)
        elif set(unique_labels) == {-1, 1}:  # Case for binary {-1, 1}
            self.bin_format = -1
        else:
            raise ValueError("Only binary labels {0,1} or {-1,1} are supported.")
        
        QP_tr = compute_imbalance_ratio(y_np)
        
        self.QP_tr = QP_tr
    
        apply_rebalancing = False
        sampling_strategy = None
        if Q_RB_S > 1:
            sampling_strategy = min(Q_RB_S / QP_tr, 1.0)
            self.Q_RB_S = QP_tr * sampling_strategy
            apply_rebalancing = True
    
        def apply_smote(x_np, y_np, w_np):
            """
            Applies SMOTE to rebalance the dataset and adjusts weights for synthetic samples.
            
            Returns:
            --------
            X_RB : numpy.ndarray
                Features of the rebalanced dataset.
            y_RB : numpy.ndarray
                Labels of the rebalanced dataset.
            w_RB : numpy.ndarray
                Weights of the rebalanced dataset.
            """
            try:
                smote = SMOTE(
                    random_state=random.randint(1, 100),
                    sampling_strategy=sampling_strategy
                )
                X_RB, y_RB = smote.fit_resample(x_np, y_np)
                X_RB = np.asarray(X_RB, dtype=NUMPY_DTYPE)
                n_synthetic = len(X_RB) - len(x_np)
                if n_synthetic > 0:
                    classes, counts = np.unique(y_np, return_counts=True)
                    minority_class = classes[np.argmin(counts)]
                    avg_weight = np.asarray(np.mean(w_np[y_np == minority_class]), dtype=NUMPY_DTYPE)
                    synthetic_weights = np.full(n_synthetic, avg_weight, dtype=NUMPY_DTYPE)
                    w_RB = np.concatenate([w_np, synthetic_weights]).astype(NUMPY_DTYPE, copy=False)
                else:
                    w_RB = w_np
                return X_RB, y_RB, w_RB
            except ValueError:
                return x_np, y_np, w_np
    
        def process_labels_and_weights(X_RB, y_RB, w_RB):
            """
            Processes rebalanced labels and weights, including optional label switching.
            
            Returns:
            --------
            X_RB : torch.Tensor
                Features tensor for the expert.
            y_RB_SW : torch.Tensor
                Adjusted labels tensor for the expert.
            w_RB_SW : torch.Tensor
                Adjusted weights tensor for the expert.
            """
            targets_sw, w_RB_SW = (
                (y_RB, w_RB)
                if self.alpha == 0 and self.beta == 0
                else label_switching(y_RB, w_RB, self.alpha, self.beta)
            )
            targets_sw = torch.from_numpy(np.asarray(targets_sw)).to(x.device)
            y_RB_SW = torch.where(
                targets_sw > 0,
                torch.tensor((1 - 2 * self.beta), device=x.device, dtype=self.dtype),
                torch.tensor(-(1 - 2 * self.alpha), device=x.device, dtype=self.dtype)
            )
            w_RB_SW = torch.from_numpy(
                np.asarray(w_RB_SW, dtype=NUMPY_DTYPE)
            ).to(x.device, dtype=self.dtype)
        
            return (
                torch.from_numpy(np.asarray(X_RB, dtype=NUMPY_DTYPE)).to(x.device, dtype=self.dtype),
                y_RB_SW,
                w_RB_SW
            )
    
        if apply_rebalancing:
            if RB_each_expert:
                # Generate unique SMOTE data for each expert
                for expert in self.experts:
                    X_RB, y_RB, w_RB = apply_smote(x_np, y_np, w_np)
                    expert.X, expert.y, expert.w = process_labels_and_weights(X_RB, y_RB, w_RB)
            else:
                # Generate a single rebalanced dataset shared by all experts
                X_RB, y_RB, w_RB = apply_smote(x_np, y_np, w_np)
                for expert in self.experts:
                    expert.X, expert.y, expert.w = process_labels_and_weights(X_RB, y_RB, w_RB)
        else:
            # No rebalancing; all experts use the original dataset
            for expert in self.experts:
                expert.X, expert.y, expert.w = process_labels_and_weights(x_np, y_np, w_np)

    def fit(self, x_train, y_train, sample_weight=None):
        """
        Fit the ensemble model using training data.
    
        Parameters:
        - x_train: Tensor or NumPy array of shape (n_samples, n_features) for training data.
        - y_train: Tensor or NumPy array of shape (n_samples,) for training labels.
        - sample_weight: Optional tensor or NumPy array of shape (n_samples,) for sample weights.
        """
        # Single conversion block: everything to self.dtype + correct device
        if len(list(self.parameters())) > 0:
            device = next(self.parameters()).device
        else:
            device = torch.device("cpu")

        if isinstance(x_train, np.ndarray):
            x_train = torch.from_numpy(
                np.asarray(x_train, dtype=NUMPY_DTYPE)
            ).to(device=device, dtype=self.dtype)
        elif isinstance(x_train, torch.Tensor):
            x_train = x_train.to(device=device, dtype=self.dtype)
        else:
            raise TypeError("x_train must be torch.Tensor or np.ndarray")

        if isinstance(y_train, np.ndarray):
            y_train = torch.from_numpy(np.asarray(y_train)).to(device=device, dtype=self.dtype)
        elif isinstance(y_train, torch.Tensor):
            y_train = y_train.to(device=device, dtype=self.dtype)
        else:
            raise TypeError("y_train must be torch.Tensor or np.ndarray")

        # Sample weights: default to ones if None
        if sample_weight is None:
            sample_weight = torch.ones_like(y_train, dtype=self.dtype, device=device)
        elif isinstance(sample_weight, np.ndarray):
            sample_weight = torch.from_numpy(
                np.asarray(sample_weight, dtype=NUMPY_DTYPE)
            ).to(device=device, dtype=self.dtype)
        elif isinstance(sample_weight, torch.Tensor):
            sample_weight = sample_weight.to(device=device, dtype=self.dtype)
        else:
            raise TypeError("sample_weight must be torch.Tensor, np.ndarray or None")
        
        # Generate internal data for experts
        self.generate_experts_data(
            x_train,
            y_train,
            sample_weight,
            Q_RB_S=self.Q_RB_S,
            RB_each_expert=False
        )
        
        # Fit expert models using the already processed sample_weight
        self.fit_expert_model(
            sample_weight,
            epochs=self.n_epoch,
            batch_size=self.n_batch,
            optim=self.optim
        )
        
        return self
                
    def fit_expert_model(self, w_train, epochs=50, batch_size=256, optim='lbfgs'):
        """
        Train experts using their stored data with a specified optimization method.
    
        Handles different base learners (Parzen, AMLP, LogReg) and optimizers (LBFGS, Adam, RMSprop, etc.).
        Sample weights are applied during training to adjust the importance of individual samples for each expert.
    
        Parameters:
        - w_train: Training weights (tensor) to scale expert-specific weights.
        - epochs: Number of training epochs (int) for gradient-based optimizers.
        - batch_size: Batch size for training with gradient-based optimizers (int).
        - optim: Optimization algorithm to use ('lbfgs', 'adam', 'rmsprop', 'sgd', 'adagrad', 'adadelta').
                 For 'Parzen' base learner, this parameter is ignored as it uses a direct fit method.
    
        Returns:
        - self: The updated model after training.
        """
    
        # Initialize weights for each expert
        weights = torch.ones(
            (self.experts[0].y.shape[0], self.num_experts),
            device=w_train.device,
            dtype=self.dtype
        )

        # Compute weights for each expert
        for i, expert in enumerate(self.experts):
            weights[:, i] = (
                compute_weights(
                    expert.y,
                    RI_C=self.Q_RB_C,
                    Q_P=self.QP_tr,
                    mode='normal'
                ).to(w_train.device, dtype=self.dtype)
                * expert.w.to(w_train.device, dtype=self.dtype)
            )  # Scale by expert's internal weights

        if self.base_learner in ['Parzen', "CalibratedBooster"]:
            for i, expert in enumerate(self.experts):
                x_np = expert.X.detach().cpu().numpy().astype(NUMPY_DTYPE, copy=False)
                y_np = expert.y.detach().cpu().numpy().astype(NUMPY_DTYPE, copy=False)
                w_np = weights[:, i].detach().cpu().numpy().astype(NUMPY_DTYPE, copy=False)
                expert.fit(x_np, y_np, w_np)  # Pass weights to Parzen fit

        elif self.base_learner in ['AMLP', 'LogReg']:
            for i, expert in enumerate(self.experts):
                x_np = expert.X.detach().cpu().numpy().astype(NUMPY_DTYPE, copy=False)
                y_np = expert.y.detach().cpu().numpy().astype(NUMPY_DTYPE, copy=False)
                expert.fit(x_np, y_np)

        elif self.base_learner == 'FAMLP':  # This condition is redundant if the previous one covers it
            if optim == 'lbfgs':
                for i, expert in enumerate(self.experts):
                    optim_LBFGS_scipy = LBFGSScipy(
                        expert.parameters(),
                        max_iter=150,
                        max_eval=150,
                        tolerance_grad=1e-04,
                        tolerance_change=10e6 * eps,  # `eps` is assumed to be defined outside
                        history_size=10
                    )
                    train_model(
                        expert.X,
                        expert.y,
                        expert,
                        self.loss_fn_e,
                        optim_LBFGS_scipy,
                        weights[:, i],
                        num_epochs=epochs,
                        batch_size=None,
                        mode=self.mode,
                        lbfgs=True,
                        debug=False
                    )
            else:
                for i, expert in enumerate(self.experts):
                    if optim == 'adam':
                        optimizer = torch.optim.Adam(expert.parameters(), lr=0.001)
                    elif optim == 'adamw':
                        optimizer = torch.optim.AdamW(expert.parameters(), lr=0.01, weight_decay=1e-2)
                    elif optim == 'rmsprop':
                        optimizer = torch.optim.RMSprop(expert.parameters(), lr=0.001)
                    elif optim == 'sgd':
                        optimizer = torch.optim.SGD(expert.parameters(), lr=0.1, momentum=0.9)
                    elif optim == 'adagrad':
                        optimizer = torch.optim.Adagrad(expert.parameters(), lr=0.01)
                    elif optim == 'adadelta':
                        optimizer = torch.optim.Adadelta(expert.parameters(), lr=0.01)
                    else:
                        raise ValueError(f"Unsupported optimizer: {optim}")
    
                    train_model(
                        expert.X,
                        expert.y,
                        expert,
                        self.loss_fn_e,
                        optimizer,
                        weights[:, i],
                        num_epochs=epochs,
                        batch_size=batch_size,
                        mode=self.mode,
                        lbfgs=False,
                        debug=False
                    )
        else:
            raise ValueError(f"Unsupported base learner: {self.base_learner}")
    
        return self
    
    # Get outputs from all experts
    def get_expert_outputs(self, x):
            """
            Get the outputs from all experts and concatenate them column-wise.
            """
            expert_outputs = self.experts[0](x)
            aux_outputs = torch.zeros_like(expert_outputs)
            for i in range(self.num_experts - 1):
                aux_outputs = self.experts[i + 1](x)
                expert_outputs = torch.cat((expert_outputs, aux_outputs), 1)
            return expert_outputs
    
    # Predict outputs of each expert
    def predict_expert_outputs(self, x):
            """
            Predict the outputs of each expert without tracking gradients.
            """
            with torch.no_grad():
                return self.get_expert_outputs(x)
    
    def forward(self, x):
            """
            This method performs the forward pass by calculating the predictions from the experts
            and returning the averaged prediction (o_pred) across experts.
            """
            if len(list(self.parameters())) > 0:
                device = next(self.parameters()).device
            else:
                device = torch.device("cpu")
        
            if isinstance(x, np.ndarray):
                x_torch = torch.from_numpy(
                    np.asarray(x, dtype=NUMPY_DTYPE)
                ).to(device=device, dtype=self.dtype)
            elif torch.is_tensor(x):
                x_torch = x.to(device=device, dtype=self.dtype)
            else:
                x_torch = torch.tensor(x, device=device, dtype=self.dtype)
        
            expert_outputs = self.predict_expert_outputs(x_torch)
            o_pred = expert_outputs.mean(dim=1)
        
            return o_pred.detach().cpu().numpy().astype(NUMPY_DTYPE, copy=False)
        
        
    def predict(self, x):
            """
            Final prediction averaging over experts and applying threshold to obtain class labels.
            """
            QP_tr = self.QP_tr
            Q_tr = self.QC * self.QP_tr
            
            Q_RB_C = min(1.0, self.Q_RB_C)  # self.Q_RB_C #
            Q_RB_S = min(1.0, self.Q_RB_S)  # self.Q_RB_S #
            
            QR_tr = max(1.0, QP_tr / (Q_RB_C * Q_RB_S))
            Q_ratio = (Q_tr / (Q_tr + QR_tr))  # 1/2 #
                   
            # Get the averaged expert predictions (o_pred)
            o_pred = self.forward(x)
        
            # Apply thresholding to get the final class labels
            y = np.ones_like(o_pred)
            eta_th = (2.0 * (self.alpha + (1.0 - self.alpha - self.beta) * Q_ratio) - 1.0)
            y[o_pred < eta_th] = self.bin_format
            
            return y.astype(int)
        
    def predict_proba(self, x):
            """
            Returns the predicted probability (o_pred) without applying threshold logic.
            This method is equivalent to predict but returns o_pred instead of y.
            """
            # Get the averaged expert predictions (o_pred)
            o_pred = self.forward(x)
            o_pred = np.asarray(o_pred, dtype=NUMPY_DTYPE)
        
            # Map from [-1,1] -> [0,1]
            p1 = (o_pred + 1.0) / 2.0
            p1 = np.clip(p1, 0.0, 1.0)
        
            p0 = 1.0 - p1
            return np.column_stack([p0, p1]).astype(NUMPY_DTYPE, copy=False)