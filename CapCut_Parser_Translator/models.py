from dataclasses import dataclass


@dataclass
class Subtitle:
    index: int
    start_us: int
    duration_us: int
    text: str
    material_id: str
