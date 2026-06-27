"""2D rigid-body two-fan drone physics. A quadcopter seen from the side:
left fan and right fan, each producing upward thrust along the drone's body.
Unequal thrust creates torque -> tilt -> the thrust vector points sideways ->
the drone translates. Gravity always pulls down. The drone must BALANCE.

State: x,y position ; vx,vy velocity ; theta tilt angle ; omega angular vel.
Control each step: (tL, tR) fan thrusts, each in [0,1]."""
import math

# ---- physical constants ----
G        = 9.8       # gravity (units/s^2)
MASS     = 1.0
ARM      = 0.35       # half-distance between the two fans (the moment arm)
INERTIA  = 0.55      # rotational inertia
TMAX     = 14.0      # max thrust per fan (each fan can hold > half weight)
LIN_DRAG = 0.12      # air drag on velocity
ANG_DRAG = 3.2       # damping on spin
DT       = 0.12      # physics timestep (s)
SUBSTEPS = 4         # integration substeps per control step

# A "hover" command: thrust per fan that exactly cancels gravity when level.
HOVER = (MASS*G/2.0)/TMAX     # ~0.35 -> fraction of TMAX

def step(state, tL, tR):
    """Advance the drone one control step under fan thrusts tL,tR in [0,1]."""
    x,y,vx,vy,th,om = state
    tL=min(1.0,max(0.0,tL)); tR=min(1.0,max(0.0,tR))
    fL=tL*TMAX; fR=tR*TMAX
    h=DT/SUBSTEPS
    for _ in range(SUBSTEPS):
        thrust=fL+fR
        # thrust acts along the drone's "up" axis, tilted by theta.
        ax = -thrust*math.sin(th)/MASS            - LIN_DRAG*vx
        ay =  thrust*math.cos(th)/MASS - G        - LIN_DRAG*vy
        # unequal fans -> torque about the centre.
        torque=(fR-fL)*ARM
        alpha = torque/INERTIA - ANG_DRAG*om
        vx+=ax*h; vy+=ay*h
        x +=vx*h; y +=vy*h
        om+=alpha*h; th+=om*h
    return (x,y,vx,vy,th,om)

def new_state(x,y):
    # start at rest, level.
    return (x,y,0.0,0.0,0.0,0.0)
