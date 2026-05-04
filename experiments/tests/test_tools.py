"""Tests del contrato base de tools y de las 5 herramientas concretas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tfg_dpo.tools import (
    REGISTRY,
    ImageGenerationTool,
    MusicGenerationTool,
    SoundEffectsTool,
    TextToSpeechTool,
    Tool,
    VideoGenerationTool,
    list_tools,
)
from tfg_dpo.tools.base import ToolResult, ToolSpec
from tfg_dpo.tools.registry import export_openai_functions, get_tool, list_names

EXPECTED = {
    "generate_video",
    "generate_image",
    "generate_music",
    "synthesize_speech",
    "generate_sfx",
}


class TestRegistry:
    def test_all_tools_registered(self) -> None:
        assert set(REGISTRY) == EXPECTED

    def test_list_names_sorted(self) -> None:
        assert list_names() == sorted(EXPECTED)

    def test_get_tool_returns_instance(self) -> None:
        tool = get_tool("generate_video")
        assert isinstance(tool, VideoGenerationTool)

    def test_get_tool_unknown_raises(self) -> None:
        with pytest.raises(KeyError, match="no registrada"):
            get_tool("non_existent")

    @pytest.mark.parametrize("modality", ["video", "image", "music", "tts", "sfx"])
    def test_filter_by_modality(self, modality: str) -> None:
        specs = list_tools(modality=modality)
        assert all(s.modality == modality for s in specs)
        assert len(specs) == 1


class TestSpec:
    @pytest.mark.parametrize("cls", list(REGISTRY.values()))
    def test_spec_is_pydantic_serializable(self, cls: type[Tool]) -> None:
        spec = cls.spec()
        assert isinstance(spec, ToolSpec)
        # Roundtrip JSON debe ser estable
        dumped = spec.model_dump_json()
        restored = ToolSpec.model_validate_json(dumped)
        assert restored == spec

    @pytest.mark.parametrize("cls", list(REGISTRY.values()))
    def test_openai_function_format(self, cls: type[Tool]) -> None:
        fn = cls.to_openai_function()
        assert fn["type"] == "function"
        assert fn["function"]["name"] == cls.name
        assert "parameters" in fn["function"]

    def test_export_openai_functions_filters_modality(self) -> None:
        fns = export_openai_functions(modality="image")
        assert len(fns) == 1
        assert fns[0]["function"]["name"] == "generate_image"


class TestVideoTool:
    def test_run_returns_result(self) -> None:
        tool = VideoGenerationTool()
        result = tool(
            prompt="Un coche eléctrico atravesando una ciudad de noche",
            duration_s=5.0,
            fps=24,
            width=480,
            height=480,
        )
        assert isinstance(result, ToolResult)
        assert result.success is True
        assert result.output["format"] == "mp4"
        assert result.output["n_frames"] == 120
        assert result.cost_usd == VideoGenerationTool.estimated_cost_usd

    def test_invalid_dimensions_rejected(self) -> None:
        with pytest.raises(ValidationError):
            VideoGenerationTool()(prompt="x" * 10, width=15, height=480)

    def test_short_prompt_rejected(self) -> None:
        with pytest.raises(ValidationError):
            VideoGenerationTool()(prompt="hi")

    def test_deterministic_asset_id(self) -> None:
        args = {
            "prompt": "Una secuencia idéntica",
            "duration_s": 5.0,
            "fps": 24,
            "width": 480,
            "height": 480,
            "num_inference_steps": 50,
            "seed": 0,
        }
        a = VideoGenerationTool()(**args)
        b = VideoGenerationTool()(**args)
        assert a.output["asset_id"] == b.output["asset_id"]


class TestImageTool:
    def test_multi_image_cost_scales(self) -> None:
        result = ImageGenerationTool()(prompt="paisaje montañoso", num_images=3)
        assert len(result.output["uris"]) == 3
        assert result.cost_usd == ImageGenerationTool.estimated_cost_usd * 3


class TestMusicTool:
    def test_default_sample_rate(self) -> None:
        result = MusicGenerationTool()(prompt="lofi beats", duration_s=15.0)
        assert result.output["sample_rate"] == 44100

    def test_invalid_duration_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MusicGenerationTool()(prompt="x" * 10, duration_s=300.0)


class TestTTSTool:
    def test_duration_estimate_scales_with_speed(self) -> None:
        slow = TextToSpeechTool()(text="hola mundo " * 20, speed=0.5)
        fast = TextToSpeechTool()(text="hola mundo " * 20, speed=2.0)
        assert slow.output["approx_duration_s"] > fast.output["approx_duration_s"]

    def test_unknown_language_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TextToSpeechTool()(text="hello", language="xx")  # type: ignore[arg-type]


class TestSFXTool:
    def test_foley_routing_when_video_provided(self) -> None:
        result = SoundEffectsTool()(
            prompt="footsteps on gravel",
            duration_s=5.0,
            source_video_uri="hf-asset://video/xyz.mp4",
        )
        assert result.output["is_foley"] is True
        assert result.output["model_repo"] == "tencent/HunyuanVideo-Foley"

    def test_no_foley_uses_default_repo(self) -> None:
        result = SoundEffectsTool()(prompt="thunder", duration_s=3.0)
        assert result.output["is_foley"] is False
        assert result.output["model_repo"] == "declare-lab/TangoFlux"
