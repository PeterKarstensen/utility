import numpy as np
import casadi as cs
from acados_template import AcadosModel

from utility.utility.geometry import ROTM2D
from utility.models.motionModels import TurnModel, TurnModelHolonomic, TurnModelHolonomicAngularRate

    
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
    
    
    
class TurnModelCasadi(TurnModel):
    def __init__(self, T: float, sigma_V: float, sigma_Omega: float):
        TurnModel.__init__(self, T, sigma_V, sigma_Omega)
        
    def fContODECA(self, xk: cs.MX, u: cs.MX, *args):
        x_diff_temp = [0]*xk.shape[0]
        x_diff_temp[0] = xk[2]*cs.cos(xk[3])
        x_diff_temp[1] = xk[2]*cs.sin(xk[3])
        x_diff_temp[2] = u[0]
        x_diff_temp[3] = xk[4]
        x_diff_temp[4] = u[1]
        return cs.vertcat(*x_diff_temp)
    
    def fDiscODECA(self, xk: cs.MX, u: cs.MX, *args):
        x_diff_temp = [0]*xk.shape[0]
        x_diff_temp[0] = xk[0] + self._T*xk[2]*cs.cos(xk[3])
        x_diff_temp[1] = xk[1] + self._T*xk[2]*cs.sin(xk[3])
        x_diff_temp[2] = xk[2] + self._T*u[0]
        x_diff_temp[3] = xk[3] + self._T*xk[4]
        x_diff_temp[4] = xk[4] + self._T*u[1]
        return cs.vertcat(*x_diff_temp)
    
    def createAcadosModel(self, KW: int):
        model = AcadosModel()
        # Define state variables
        x = cs.SX.sym("x")         # Position x
        y = cs.SX.sym("y")         # Position y
        theta = cs.SX.sym("theta") # Heading angle
        v = cs.SX.sym("v")         # Linear velocity (control)
        omega = cs.SX.sym("omega") # Angular velocity (control)
        a = cs.SX.sym("a")
        omega_dot = cs.SX.sym("omega_dot")

        # State and control vectors
        x_state = cs.vertcat(x, y, v, theta, omega)
        u_control = cs.vertcat(a, omega_dot)

        # Dynamics equations
        x_k1 = cs.vertcat(x + self._T * v * cs.SX.cos(theta),  # x_{k+1}
                    y + self._T * v * cs.SX.sin(theta),  # y_{k+1}
                    v + self._T * a,                  # v_{k+1}
                    theta + self._T * omega,            # theta_{k+1}
                    omega + self._T * omega_dot)        # omega_{k+1}
        # Set model
        model.x = x_state
        model.u = u_control
        model.disc_dyn_expr = x_k1  # Explicit dynamics
        model.name = "unicycle_model_KW_" + str(KW)
        return model
    
    
    
    
    
class TurnModelHolonomicCasadi(TurnModelHolonomic):
    def __init__(self, T: float, Q: np.ndarray):
        TurnModelHolonomic.__init__(self, T, Q)
    
    def fContODECA(self, xk: cs.MX, u: cs.MX, *args):
        x_diff_temp = [0]*xk.shape[0]
        x_diff_temp[0] = xk[2]*cs.cos(xk[4]) - xk[3]*cs.sin(xk[4])
        x_diff_temp[1] = xk[2]*cs.sin(xk[4]) + xk[3]*cs.cos(xk[4])
        x_diff_temp[2] = u[0]
        x_diff_temp[3] = u[1]
        x_diff_temp[4] = xk[5]
        x_diff_temp[5] = u[2]
        return cs.vertcat(*x_diff_temp)
    
    def fDiscODECA(self, xk: cs.MX, u: cs.MX, *args):
        x_diff_temp = [0]*xk.shape[0]
        x_diff_temp[0] = xk[0] + self._T*(xk[2]*cs.cos(xk[4]) - xk[3]*cs.sin(xk[4]))
        x_diff_temp[1] = xk[1] + self._T*(xk[2]*cs.sin(xk[4]) + xk[3]*cs.cos(xk[4]))
        x_diff_temp[2] = xk[2] + self._T*u[0]
        x_diff_temp[3] = xk[3] + self._T*u[1]
        x_diff_temp[4] = xk[4] + self._T*xk[5]
        x_diff_temp[5] = xk[5] + self._T*u[2]
        return cs.vertcat(*x_diff_temp)
    
    def createAcadosModel(self, KW: int):
        model = AcadosModel()
        # Define state variables
        x = cs.SX.sym("x")         # Position x
        y = cs.SX.sym("y")         # Position y
        theta = cs.SX.sym("theta") # Heading angle
        vx = cs.SX.sym("vx")         # Linear velocity (control)
        vy = cs.SX.sym("vy")         # Linear velocity (control)
        omega = cs.SX.sym("omega") # Angular velocity (control)
        ax = cs.SX.sym("ax")
        ay = cs.SX.sym("ay")
        omega_dot = cs.SX.sym("omega_dot")

        # State and control vectors
        x_state = cs.vertcat(x, y, vx, vy, theta, omega)
        u_control = cs.vertcat(ax, ay, omega_dot)

        # Dynamics equations
        x_k1 = cs.vertcat(x + self._T * ( vx * cs.SX.cos(theta) - vy * cs.SX.sin(theta)),  # x_{k+1}
                          y + self._T * ( vx * cs.SX.sin(theta) + vy * cs.SX.cos(theta)),  # y_{k+1}
                          vx + self._T * ax,                  # v_{k+1}
                          vy + self._T * ay,
                          theta + self._T * omega,            # theta_{k+1}
                          omega + self._T * omega_dot)        # omega_{k+1}
        # Set model
        model.x = x_state
        model.u = u_control
        model.disc_dyn_expr = x_k1  # Explicit dynamics
        model.name = "unicycle_model_Holonomic_KW" + str(KW) 
        return model
    
    
       
    
class TurnModelHolonomicAngularRateCasadi(TurnModelHolonomicAngularRate):
    def __init__(self, T: float, Q: np.ndarray):
        TurnModelHolonomicAngularRate.__init__(self, T, Q)
    
    def fContODECA(self, xk: cs.MX, u: cs.MX, *args):
        x_diff_temp = [0]*xk.shape[0]
        x_diff_temp[0] = xk[2]*cs.cos(xk[4]) - xk[3]*cs.sin(xk[4])
        x_diff_temp[1] = xk[2]*cs.sin(xk[4]) + xk[3]*cs.cos(xk[4])
        x_diff_temp[2] = u[0]
        x_diff_temp[3] = u[1]
        x_diff_temp[4] = u[2]
        return cs.vertcat(*x_diff_temp)
    
    def fDiscODECA(self, xk: cs.MX, u: cs.MX, *args):
        x_diff_temp = [0]*xk.shape[0]
        x_diff_temp[0] = xk[0] + self._T*(xk[2]*cs.cos(xk[4]) - xk[3]*cs.sin(xk[4]))
        x_diff_temp[1] = xk[1] + self._T*(xk[2]*cs.sin(xk[4]) + xk[3]*cs.cos(xk[4]))
        x_diff_temp[2] = xk[2] + self._T*u[0]
        x_diff_temp[3] = xk[3] + self._T*u[1]
        x_diff_temp[4] = xk[4] + self._T*u[2]
        return cs.vertcat(*x_diff_temp)
    
    def createAcadosModel(self, KW: int):
        model = AcadosModel()
        # Define state variables
        x = cs.SX.sym("x")         # Position x
        y = cs.SX.sym("y")         # Position y
        theta = cs.SX.sym("theta") # Heading angle
        vx = cs.SX.sym("vx")         # Linear velocity (control)
        vy = cs.SX.sym("vy")         # Linear velocity (control)
        ax = cs.SX.sym("ax")
        ay = cs.SX.sym("ay")
        omega_dot = cs.SX.sym("omega_dot")

        # State and control vectors
        x_state = cs.vertcat(x, y, vx, vy, theta)
        u_control = cs.vertcat(ax, ay, omega_dot)

        # Dynamics equations
        x_k1 = cs.vertcat(x + self._T * ( vx * cs.SX.cos(theta) - vy * cs.SX.sin(theta)),  # x_{k+1}
                          y + self._T * ( vx * cs.SX.sin(theta) + vy * cs.SX.cos(theta)),  # y_{k+1}
                          vx + self._T * ax,                  # v_{k+1}
                          vy + self._T * ay,
                          theta + self._T * omega_dot)        # theta_{k+1}
        # Set model
        model.x = x_state
        model.u = u_control
        model.disc_dyn_expr = x_k1  # Explicit dynamics
        model.name = "unicycle_model_Holonomic_KW" + str(KW) 
        return model