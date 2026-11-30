class RobotError(Exception):
    pass

class NotExecuted(RobotError):
    pass

class Blocked(RobotError):
    pass

class Dropped(RobotError):
    pass
