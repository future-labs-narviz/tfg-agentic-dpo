"""Catálogo extendido de prompts agénticos por escenario.

Cada escenario representa una intención del usuario que el agente DPO debe
saber resolver invocando la combinación correcta de herramientas. La unidad
fundamental es :class:`PromptCase`: un prompt natural en castellano más los
metadatos necesarios para reproducir el ejemplo (escenario, parámetros
sugeridos, tools esperadas).

El catálogo se diseñó con tres criterios:

1. **Cobertura modal balanceada**: cada herramienta aparece en al menos un
   escenario y en al menos un prompt multi-tool.
2. **Diversidad léxica**: los prompts evitan plantillas repetitivas para
   no producir un dataset trivial. Combinan distintos sectores (publicidad,
   educación, redes sociales, podcast, branding, eventos).
3. **Granularidad realista**: las longitudes y complejidades varían entre
   peticiones cortas (1 herramienta) y pipelines multi-paso (3-4 tools).

Para añadir nuevos escenarios basta con declarar una nueva subclase de
:class:`PromptScenario` y un :class:`PromptCatalog.SCENARIOS` entry; el resto
del paquete (generador agéntico, validador, CLI) los detecta automáticamente.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar


class Scenario(StrEnum):
    """Escenarios que el agente debe saber resolver."""

    SHORT_AD_VIDEO = "short_ad_video"
    PRODUCT_IMAGE = "product_image"
    LANDSCAPE_POSTER = "landscape_poster"
    NARRATED_DEMO = "narrated_demo"
    VOICE_MESSAGE = "voice_message"
    AMBIENT_MUSIC = "ambient_music"
    SFX_SCENE = "sfx_scene"
    SOCIAL_REEL = "social_reel"
    EDUCATIONAL_CLIP = "educational_clip"
    PODCAST_INTRO = "podcast_intro"
    EVENT_TEASER = "event_teaser"
    BRAND_IDENTITY = "brand_identity"


@dataclass(frozen=True, slots=True)
class PromptCase:
    """Plantilla concreta dentro de un escenario."""

    scenario: Scenario
    prompt: str
    expected_tools: tuple[str, ...]
    """Tools que la trayectoria preferida debe invocar (en orden)."""

    sector: str = "general"


_SHORT_AD_VIDEO: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.SHORT_AD_VIDEO,
        prompt="Genera un anuncio de 8 segundos para unas zapatillas urbanas en una azotea de Madrid al atardecer.",
        expected_tools=("generate_video",),
        sector="moda",
    ),
    PromptCase(
        scenario=Scenario.SHORT_AD_VIDEO,
        prompt="Crea un clip publicitario de 5 segundos para una bebida energética citando un skater en pleno salto.",
        expected_tools=("generate_video",),
        sector="bebidas",
    ),
    PromptCase(
        scenario=Scenario.SHORT_AD_VIDEO,
        prompt="Necesito un spot de 6 segundos de un coche eléctrico atravesando una ciudad nocturna lluviosa.",
        expected_tools=("generate_video",),
        sector="automoción",
    ),
    PromptCase(
        scenario=Scenario.SHORT_AD_VIDEO,
        prompt="Produce un vídeo de 8 segundos para una cafetería de especialidad con planos de extracción y vapor.",
        expected_tools=("generate_video",),
        sector="hostelería",
    ),
    PromptCase(
        scenario=Scenario.SHORT_AD_VIDEO,
        prompt="Genera un clip de 5 segundos para una marca de cosmética sostenible con texturas naturales.",
        expected_tools=("generate_video",),
        sector="cosmética",
    ),
)


_PRODUCT_IMAGE: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.PRODUCT_IMAGE,
        prompt="Imagen de producto de unas gafas de sol minimalistas sobre fondo blanco con sombras suaves.",
        expected_tools=("generate_image",),
        sector="moda",
    ),
    PromptCase(
        scenario=Scenario.PRODUCT_IMAGE,
        prompt="Render fotorrealista de un reloj de cuero marrón en primer plano con detalle de costura.",
        expected_tools=("generate_image",),
        sector="moda",
    ),
    PromptCase(
        scenario=Scenario.PRODUCT_IMAGE,
        prompt="Foto de una taza de cerámica artesanal humeante junto a una libreta de cuero abierta.",
        expected_tools=("generate_image",),
        sector="hogar",
    ),
    PromptCase(
        scenario=Scenario.PRODUCT_IMAGE,
        prompt="Imagen de catálogo para una mochila técnica de senderismo en un sendero de montaña al amanecer.",
        expected_tools=("generate_image",),
        sector="outdoor",
    ),
    PromptCase(
        scenario=Scenario.PRODUCT_IMAGE,
        prompt="Bodegón cenital de auriculares inalámbricos sobre superficie de mármol con accesorios.",
        expected_tools=("generate_image",),
        sector="electrónica",
    ),
)


_LANDSCAPE_POSTER: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.LANDSCAPE_POSTER,
        prompt="Diseña un cartel para un retiro de yoga en la Patagonia con música ambiente acorde.",
        expected_tools=("generate_image", "generate_music"),
        sector="bienestar",
    ),
    PromptCase(
        scenario=Scenario.LANDSCAPE_POSTER,
        prompt="Genera la portada y la pista de un concierto de jazz en un club de Madrid de los años cincuenta.",
        expected_tools=("generate_image", "generate_music"),
        sector="cultura",
    ),
    PromptCase(
        scenario=Scenario.LANDSCAPE_POSTER,
        prompt="Crea un póster minimalista de un festival de cine independiente con su sintonía instrumental.",
        expected_tools=("generate_image", "generate_music"),
        sector="cultura",
    ),
    PromptCase(
        scenario=Scenario.LANDSCAPE_POSTER,
        prompt="Diseña la imagen y la música ambiente de una exposición sobre arte digital sostenible.",
        expected_tools=("generate_image", "generate_music"),
        sector="cultura",
    ),
)


_NARRATED_DEMO: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.NARRATED_DEMO,
        prompt="Produce un vídeo demostrativo narrado de un robot doméstico con efectos de sonido coherentes.",
        expected_tools=("generate_video", "synthesize_speech", "generate_sfx"),
        sector="electrónica",
    ),
    PromptCase(
        scenario=Scenario.NARRATED_DEMO,
        prompt="Crea una demo audiovisual de una aplicación móvil con voz en off explicando los pasos.",
        expected_tools=("generate_video", "synthesize_speech"),
        sector="tecnología",
    ),
    PromptCase(
        scenario=Scenario.NARRATED_DEMO,
        prompt="Genera un tutorial corto narrado sobre cómo preparar pan de masa madre con planos cenitales.",
        expected_tools=("generate_video", "synthesize_speech"),
        sector="gastronomía",
    ),
    PromptCase(
        scenario=Scenario.NARRATED_DEMO,
        prompt="Produce un vídeo explicativo narrado del ciclo del agua con foley de lluvia y río.",
        expected_tools=("generate_video", "synthesize_speech", "generate_sfx"),
        sector="educación",
    ),
)


_VOICE_MESSAGE: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.VOICE_MESSAGE,
        prompt="Hola, te llamo para confirmar la reunión del próximo jueves a las cinco de la tarde.",
        expected_tools=("synthesize_speech",),
        sector="comunicación",
    ),
    PromptCase(
        scenario=Scenario.VOICE_MESSAGE,
        prompt="Buenos días, le recordamos su cita médica mañana a las nueve y media.",
        expected_tools=("synthesize_speech",),
        sector="salud",
    ),
    PromptCase(
        scenario=Scenario.VOICE_MESSAGE,
        prompt="Mensaje de bienvenida para los nuevos suscriptores de la newsletter quincenal.",
        expected_tools=("synthesize_speech",),
        sector="comunicación",
    ),
    PromptCase(
        scenario=Scenario.VOICE_MESSAGE,
        prompt="Aviso para clientes: el local cerrará el próximo lunes por inventario anual.",
        expected_tools=("synthesize_speech",),
        sector="retail",
    ),
)


_AMBIENT_MUSIC: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.AMBIENT_MUSIC,
        prompt="Compón treinta segundos de música ambiente lo-fi para una sesión de estudio nocturna.",
        expected_tools=("generate_music",),
        sector="bienestar",
    ),
    PromptCase(
        scenario=Scenario.AMBIENT_MUSIC,
        prompt="Genera una pieza orquestal de un minuto en clave menor para una escena de tensión narrativa.",
        expected_tools=("generate_music",),
        sector="audiovisual",
    ),
    PromptCase(
        scenario=Scenario.AMBIENT_MUSIC,
        prompt="Crea una intro instrumental de quince segundos con percusión tribal para un podcast de viajes.",
        expected_tools=("generate_music",),
        sector="podcast",
    ),
    PromptCase(
        scenario=Scenario.AMBIENT_MUSIC,
        prompt="Necesito veinte segundos de jazz suave para el cierre de un cortometraje sobre Madrid.",
        expected_tools=("generate_music",),
        sector="audiovisual",
    ),
)


_SFX_SCENE: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.SFX_SCENE,
        prompt="Genera el sonido de pasos sobre grava acercándose en una noche de tormenta.",
        expected_tools=("generate_sfx",),
        sector="audiovisual",
    ),
    PromptCase(
        scenario=Scenario.SFX_SCENE,
        prompt="Produce el efecto de una taza de café cayendo al suelo y rompiéndose en pedazos.",
        expected_tools=("generate_sfx",),
        sector="audiovisual",
    ),
    PromptCase(
        scenario=Scenario.SFX_SCENE,
        prompt="Crea ambiente de cafetería con conversaciones de fondo, música tenue y máquina de espresso.",
        expected_tools=("generate_sfx",),
        sector="audiovisual",
    ),
)


_SOCIAL_REEL: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.SOCIAL_REEL,
        prompt="Crea un reel vertical de quince segundos con planos de comida callejera asiática y música acorde.",
        expected_tools=("generate_video", "generate_music"),
        sector="redes sociales",
    ),
    PromptCase(
        scenario=Scenario.SOCIAL_REEL,
        prompt="Necesito un reel de diez segundos sobre rutina matutina con voz en off motivacional.",
        expected_tools=("generate_video", "synthesize_speech"),
        sector="redes sociales",
    ),
    PromptCase(
        scenario=Scenario.SOCIAL_REEL,
        prompt="Genera un reel publicitario para una marca de café sostenible con imagen, música y voz.",
        expected_tools=("generate_video", "generate_music", "synthesize_speech"),
        sector="redes sociales",
    ),
)


_EDUCATIONAL_CLIP: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.EDUCATIONAL_CLIP,
        prompt="Produce un clip educativo narrado de un minuto explicando qué es la fotosíntesis.",
        expected_tools=("generate_video", "synthesize_speech"),
        sector="educación",
    ),
    PromptCase(
        scenario=Scenario.EDUCATIONAL_CLIP,
        prompt="Crea una explicación visual y narrada de cuarenta segundos sobre el teorema de Bayes.",
        expected_tools=("generate_image", "synthesize_speech"),
        sector="educación",
    ),
    PromptCase(
        scenario=Scenario.EDUCATIONAL_CLIP,
        prompt="Genera un microvideo explicativo de la convergencia del descenso de gradiente con voz en off.",
        expected_tools=("generate_video", "synthesize_speech"),
        sector="educación",
    ),
)


_PODCAST_INTRO: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.PODCAST_INTRO,
        prompt="Crea la intro de quince segundos de un podcast sobre ciencia ficción con música y locución.",
        expected_tools=("generate_music", "synthesize_speech"),
        sector="podcast",
    ),
    PromptCase(
        scenario=Scenario.PODCAST_INTRO,
        prompt="Genera la cabecera de un podcast de cocina con jingle alegre y bienvenida hablada.",
        expected_tools=("generate_music", "synthesize_speech"),
        sector="podcast",
    ),
    PromptCase(
        scenario=Scenario.PODCAST_INTRO,
        prompt="Diseña la apertura de veinte segundos de un podcast sobre IA con sintonía electrónica y voz.",
        expected_tools=("generate_music", "synthesize_speech"),
        sector="podcast",
    ),
)


_EVENT_TEASER: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.EVENT_TEASER,
        prompt="Genera un teaser audiovisual de un congreso de tecnología con imagen, música y voz en off.",
        expected_tools=("generate_image", "generate_music", "synthesize_speech"),
        sector="eventos",
    ),
    PromptCase(
        scenario=Scenario.EVENT_TEASER,
        prompt="Produce un teaser para una maratón solidaria con planos en movimiento y banda sonora épica.",
        expected_tools=("generate_video", "generate_music"),
        sector="eventos",
    ),
)


_BRAND_IDENTITY: tuple[PromptCase, ...] = (
    PromptCase(
        scenario=Scenario.BRAND_IDENTITY,
        prompt="Diseña la imagen y el jingle corporativo de una marca de cervezas artesanas del norte de España.",
        expected_tools=("generate_image", "generate_music"),
        sector="branding",
    ),
    PromptCase(
        scenario=Scenario.BRAND_IDENTITY,
        prompt="Genera el isotipo, la sintonía y un mensaje hablado de bienvenida para una clínica dental.",
        expected_tools=("generate_image", "generate_music", "synthesize_speech"),
        sector="branding",
    ),
)


class PromptCatalog:
    """Catálogo de prompts agrupado por escenario.

    Expone un mapeo ``SCENARIOS`` que asocia cada :class:`Scenario` con la
    tupla de :class:`PromptCase` correspondiente. La adición de nuevos
    escenarios solo requiere crear la tupla y registrarla aquí.
    """

    SCENARIOS: ClassVar[dict[Scenario, tuple[PromptCase, ...]]] = {
        Scenario.SHORT_AD_VIDEO: _SHORT_AD_VIDEO,
        Scenario.PRODUCT_IMAGE: _PRODUCT_IMAGE,
        Scenario.LANDSCAPE_POSTER: _LANDSCAPE_POSTER,
        Scenario.NARRATED_DEMO: _NARRATED_DEMO,
        Scenario.VOICE_MESSAGE: _VOICE_MESSAGE,
        Scenario.AMBIENT_MUSIC: _AMBIENT_MUSIC,
        Scenario.SFX_SCENE: _SFX_SCENE,
        Scenario.SOCIAL_REEL: _SOCIAL_REEL,
        Scenario.EDUCATIONAL_CLIP: _EDUCATIONAL_CLIP,
        Scenario.PODCAST_INTRO: _PODCAST_INTRO,
        Scenario.EVENT_TEASER: _EVENT_TEASER,
        Scenario.BRAND_IDENTITY: _BRAND_IDENTITY,
    }

    @classmethod
    def all_cases(cls) -> tuple[PromptCase, ...]:
        """Devuelve la concatenación inmutable de todos los casos."""
        return tuple(case for cases in cls.SCENARIOS.values() for case in cases)

    @classmethod
    def by_scenario(cls, scenario: Scenario) -> tuple[PromptCase, ...]:
        """Devuelve los casos pertenecientes a un escenario concreto."""
        return cls.SCENARIOS[scenario]

    @classmethod
    def scenarios(cls) -> Sequence[Scenario]:
        """Lista ordenada de escenarios disponibles."""
        return tuple(cls.SCENARIOS)

    @classmethod
    def total(cls) -> int:
        """Número total de casos en el catálogo."""
        return sum(len(cases) for cases in cls.SCENARIOS.values())

    @classmethod
    def coverage_by_tool(cls) -> dict[str, int]:
        """Cuenta de casos en los que aparece cada tool."""
        counts: dict[str, int] = {}
        for case in cls.all_cases():
            for tool in case.expected_tools:
                counts[tool] = counts.get(tool, 0) + 1
        return counts
