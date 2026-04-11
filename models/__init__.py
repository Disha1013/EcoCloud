"""Models package."""
from .ml_models import CarbonFootprintMLModel, HeuristicModel, EnergyConsumptionModel

try:
    from .deep_learning_model import DeepLearningCarbonModel, LSTMCarbonModel, EnsembleModel
except ImportError:
    pass
