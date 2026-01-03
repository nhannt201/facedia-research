"""
FaceDia API Package
"""

from .main import app
from .config import get_config, AppConfig

__all__ = ['app', 'get_config', 'AppConfig']
