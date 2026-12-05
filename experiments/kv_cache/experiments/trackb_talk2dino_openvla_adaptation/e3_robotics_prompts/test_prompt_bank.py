from robotics_prompt_bank import build_text_prompts
from inference_text import require_checkpoint_prompt_variant

def test_general_and_roles():
    assert build_text_prompts("bowl", "manipulated_object") == (
        "a photo of the bowl.", "the bowl in a robotic workspace.", "the visible part of the bowl.")
    assert build_text_prompts("ignored", "robot_gripper") == (
        "the robotic gripper.", "the robotic end effector.", "the parallel-jaw robotic gripper.")
    assert build_text_prompts("ignored", "robot_arm") == (
        "the robot arm.", "the articulated robotic arm.", "the robotic manipulator.")
    assert build_text_prompts("ignored", "robot_mount") == (
        "the robot mount.", "the mounting base of the robotic arm.", "the robot arm base in a robotic workspace.")

def test_checkpoint_bank_guard():
    require_checkpoint_prompt_variant({'prompt_variant':'robotics_specific_clipped_templates','prompt_bank_fingerprint':'abc'})
    try:
        require_checkpoint_prompt_variant({'prompt_variant':'original_seven_templates','prompt_bank_fingerprint':'abc'})
    except RuntimeError:
        pass
    else:
        raise AssertionError('original checkpoint must not load with robotics prompt bank')
