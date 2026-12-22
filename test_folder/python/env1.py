import genesis as gs
import torch
from genesis_forge import ManagedEnvironment
from genesis_forge.managers import (
    ActuatorManager,
    EventManager,
    ObservationManager,
    PositionActionManager,
    RewardManager,
    TerminationManager,
   VelocityCommandManager
)

from genesis_forge.mdp import observations,reset,rewards,terminations



Target_x_velocity = 0.2


class Leg2v6(ManagedEnvironment):
    # test enviroment for my leg2robot
    def __init__(
        self,
        num_envs: int = 1,
        dt: float = 1 / 50,
        max_episode_length_s: int | None = 20,
        headless: bool = True,
    ):
        
        super().__init__(
            num_envs=num_envs,
            dt=dt,
            max_episode_length_sec=max_episode_length_s,
            max_episode_random_scaling=0.1,
        )
        
        #construct the scene
        
        self.scene = gs.Scene(
            show_viewer=not headless,
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(-2.5, -1.5, 1.0),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(1))),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
                max_collision_pairs=30,
            ),
        )
    
        # Create terrain
        self.terrain = self.scene.add_entity(gs.morphs.Plane())
        
        # Robot
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(
                file="test_folder/leg2v6esp32v2_mjf/leg2v6esp32.xml",
                pos=(0.0, 0.0, 0.0),
                quat=(1.0, 0.0, 0.0, 0.002),
                batch_fixed_verts=True
            ))
        
        
        
        # Camera, for headless video recording
        self.camera = self.scene.add_camera(
            pos=(-2.0, -1.5, 1.75),
            lookat=(0.0, 0.0, 0.0),
            res=(1280, 720),
            fov=40,
            env_idx=0,
            debug=True,
        )
        self.camera.follow_entity(self.robot)
        if self.scene.viewer is not None:
            self.scene.viewer.follow_entity(self.robot)

    def config(self):
        """
        Configure the environment managers
        """

        # Set the target robot direction, along the X axis
        self.target_linear_velocity = torch.tensor(
            [Target_x_velocity, 0.0], device=gs.device, dtype=gs.tc_float
        ).repeat(self.num_envs, 1)

        ##
        # Events
        # i.e. what happens to the robot at the start of an episode
        self.event_manager = EventManager(
            self,
            on_reset={
                # Reset the robot's initial position
                "position": {
                    "fn": reset.position(),
                },
            },
        )

        ##
        # Joint Actions
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=["right_dye_joint",
    "left_dye_joint",
    "right_knee_joint",
    "left_knee_joint",
    "right_foot_joint",
    "left_foot_joint",],
            default_pos={"right_dye_joint":0.0,
    "left_dye_joint":0.0,
    "right_knee_joint":0.2,
    "left_knee_joint":-0.2,
    "right_foot_joint":0.0,
    "left_foot_joint":0.0,
            },
            kp=20,
            kv=20.0,
        )
        self.action_manager = PositionActionManager(
            self,scale=1.0,
            use_default_offset=True,
            actuator_manager=self.actuator_manager,
        )
        
        
        

        
        ##
        # Rewards
        RewardManager(
            self,
            logging_enabled=True,
            cfg={
                # Make sure the robot stays standing at a reasonable height (0.3 meters)
                "height_target": {
                    "weight": -50,
                    "fn": rewards.base_height(
                        target_height=0.21,
                    ),
                },
                # Encourage the robot to follow the target linear velocity
                "target_linear_velocity": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_lin_vel(
                        command=self.target_linear_velocity,
                    ),
                },
                # Discourage the robot from bounding up and down (z-axis linear velocity)
                "linear_velocity_penalty": {
                    "weight": -3.0,
                    "fn": rewards.lin_vel_z_l2(frame="base"),
                    
                },
                # Penalize excessive angular velocity in the x and y axes (roll and pitch)
                "angular_velocity_penalty": {
                    "weight": -10.0,
                    "fn": rewards.ang_vel_xy_l2(frame="base"),
                },
                # Discourage the robot from making jittery actuator movements
                # by penalizing actions that change back-and-forth a lot
                "action_rate": {
                    "weight": -0.01,
                    "fn": rewards.action_rate_l2(),
                },
            },
        )

        ##
        # Termination conditions
        self.termination_manager = TerminationManager(
            self,
            logging_enabled=True,
            term_cfg={
                # The episode ended
                "timeout": {
                    "fn": terminations.timeout(),
                    "time_out": True,
                },
                # Terminate if the robot tips over too much
                "fall_over": {
                    "fn": terminations.bad_orientation(
                        limit_angle=0.0,  # degrees
                    ),
                },
            },
        )

        ##
        # Observations
        ObservationManager(
            self,
            cfg={
                "angle_velocity": {
                    "fn": observations.entity_angular_velocity(),
                },
                "linear_velocity": {
                    "fn": observations.entity_linear_velocity(),
                },
                "projected_gravity": {
                    "fn": observations.entity_projected_gravity(),
                },
                "dof_position": {
                    "fn": observations.entity_dofs_position(
                        action_manager=self.action_manager
                    ),
                },
                "dof_velocity": {
                    "fn": observations.entity_dofs_velocity(
                        action_manager=self.action_manager
                    ),
                    "scale": 0.05,
                },
                "actions": {
                    "fn": observations.current_actions(),
                },
            },
        )