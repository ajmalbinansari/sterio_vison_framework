from enum import Enum


class ModuleType(Enum):
    STEREO_VISION = "stereo_vision"
    OBJECT_DETECTION = "object_detection"
    COORDINATE_3D = "coordinate_3d"
    VISUALIZATION = "visualization"
    CONFIGURATION = "configuration"