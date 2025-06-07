class StereoFrameworkError(Exception):
    """Base exception for stereo detection framework"""
    pass


class CalibrationError(StereoFrameworkError):
    """Errors related to camera calibration"""
    pass


class ProcessingError(StereoFrameworkError):
    """Errors during image processing"""
    pass


class InvalidDisparityError(ProcessingError):
    """Invalid disparity value encountered"""
    pass