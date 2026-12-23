import os,re,torch,gymnasium as gym
from pathlib import Path
from xml.etree import ElementTree as ET
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import TerminationTermCfg,CommandTerm
from isaaclab.utils import configclass
from whole_body_tracking.tasks.tracking.tracking_env_cfg import TrackingEnvCfg
from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from dr_bank import Bank,BODIES
from dr_command import DRCommand

# Gains are keyed by joint name, independent of Isaac Lab's DOF order.
PD_GAINS = {
    'waist_z_joint': (200., 10.),
    'waist_x_joint': (200., 3.),
    'waist_y_joint': (200., 6.),
    'neck_z_joint': (0., 0.),
    'neck_y_joint': (0., 0.),
}
for side in ('left', 'right'):
    for part, gains in {
        'shoulder_y': (100., 5.), 'shoulder_x': (100., 5.),
        'shoulder_z': (100., 5.), 'elbow': (100., 5.),
        'wrist_z': (80., 3.), 'wrist_y': (80., 3.), 'wrist_x': (80., 3.),
        'hip_y': (300., 10.), 'hip_x': (300., 10.),
        'hip_z': (300., 10.), 'knee': (300., 10.),
        'ankle_y': (80., 3.), 'ankle_x': (30., 1.),
    }.items():
        PD_GAINS[f'{side}_{part}_joint'] = gains

def robot():
    path=Path(os.environ['DR_URDF']).resolve(strict=True)
    tree=ET.parse(path)
    for mesh in tree.iter('mesh'):
        (path.parent/mesh.attrib['filename']).resolve(strict=True)
    motors={}
    scales={}
    for j in tree.findall('joint'):
        if j.get('type')=='fixed': continue
        name=j.get('name')
        lim=j.find('limit')
        torque=float(lim.get('effort'))
        vel=float(lim.get('velocity'))
        kp,kd=PD_GAINS[name]
        if kp <= 0:
            raise ValueError(f'{name} must be fixed in the 29-DOF URDF')
        scales[name]=.25*torque/kp
        motors[name]=ImplicitActuatorCfg(joint_names_expr=[name],effort_limit_sim=torque,
            velocity_limit_sim=vel,stiffness=kp,damping=kd)
    if len(motors)!=29: raise ValueError('Expected DR02 Pro 29 DOF')
    spawn=sim.UrdfFileCfg(asset_path=str(path),fix_base=False,merge_fixed_joints=True,
        activate_contact_sensors=True,articulation_props=sim.ArticulationRootPropertiesCfg(
        enabled_self_collisions=True,solver_position_iteration_count=8,solver_velocity_iteration_count=4),
        joint_drive=sim.UrdfConverterCfg.JointDriveCfg(
        gains=sim.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0,damping=0)))
    return ArticulationCfg(prim_path="{ENV_REGEX_NS}/Robot",spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.94),joint_pos={'.*':0.},joint_vel={'.*':0.}),
        soft_joint_pos_limit_factor=.95,actuators=motors),scales

def end(env):
    return env.episode_length_buf>=env.command_manager.get_term('motion').span

@configclass
class DRFlat(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot,self.actions.joint_pos.scale=robot()
        m=self.commands.motion
        m.class_type=DRCommand
        m.motion_file=os.environ['PLAT_MOTION']
        m.anchor_body_name='body'
        m.body_names=list(BODIES)
        m.debug_vis=False
        self.events.base_com.params['asset_cfg'].body_names='body'
        ee=[s+'_'+k+'_x_link' for k in ('ankle','wrist') for s in ('left','right')]
        self.terminations.ee_body_pos.params['body_names']=ee
        self.rewards.undesired_contacts.params['sensor_cfg'].body_names=['^(?!(?:'+'|'.join(ee)+')$).+$']
        self.terminations.time_out=TerminationTermCfg(func=end,time_out=False)
        self.episode_length_s=max(10.,(int(os.environ['PLAT_H'])+3)*self.decimation*self.sim.dt)

@configclass
class DRPPO(G1FlatPPORunnerCfg):
    experiment_name='dr02_pro_multi'

gym.register(id='Tracking-Flat-DR02-Pro-v0',entry_point='isaaclab.envs:ManagerBasedRLEnv',
    disable_env_checker=True,kwargs=dict(env_cfg_entry_point=DRFlat,rsl_rl_cfg_entry_point=DRPPO))


