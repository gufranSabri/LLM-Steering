from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LensTeachConfig:
    teacher: str = "lens"
    sites: str = "qv"
    num_heads: int = 32
    parts: int = 3
    temperature: float = 2.0
    label_logit: float = 6.0

    own_samples: int = 4
    reason_tries: int = 3
    write_temperature: float = 1.0
    write_top_p: float = 0.9
    write_batch_size: int = 32

    beta: float = 0.5
    sigma: float = 1e-3
    lr: float = 1e-2
    epochs: int = 3
    batch_size: int = 4
    micro_batch_size: int = 16

    push_files: list[str] = field(default_factory=list)
    gammas: list[float] = field(default_factory=lambda: [0.0, 0.5, 1.0])
    cutoff: float = 0.1
    tune_batch_size: int = 16

    detector_config: str = "configs/detector.yaml"
    head_c: float = 1.0
    capture_batch_size: int = 16

    def validate(self) -> None:
        self.gammas = [float(g) for g in self.gammas]
        if self.teacher not in ("lens", "labels"):
            raise ValueError(f"lens_teach.teacher must be lens or labels, got {self.teacher!r}")
        if self.sites not in ("q", "v", "qv"):
            raise ValueError(f"lens_teach.sites must be q, v or qv, got {self.sites!r}")
        if not self.gammas or min(self.gammas) < 0:
            raise ValueError("lens_teach.gammas must list at least one value, all >= 0")
        if self.parts < 2 or self.own_samples < 2 or self.reason_tries < 2:
            raise ValueError("lens_teach.parts, own_samples and reason_tries must be >= 2")
        if not 0.0 < self.cutoff < 1.0:
            raise ValueError("lens_teach.cutoff must be in (0, 1)")
        for name in ("num_heads", "write_batch_size", "epochs", "batch_size", "micro_batch_size", "tune_batch_size", "capture_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"lens_teach.{name} must be >= 1")
        for name in ("temperature", "label_logit", "beta", "lr"):
            if getattr(self, name) <= 0:
                raise ValueError(f"lens_teach.{name} must be > 0")


METHOD_CONFIG = LensTeachConfig
