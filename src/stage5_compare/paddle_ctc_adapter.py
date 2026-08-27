"""Version-isolated access to PaddleOCR's pre-decode CTC recognition output."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .ctc_evidence import CoordinateMap, ctc_collapse, normalize_ctc_scores


DEFAULT_MODEL_NAME = "devanagari_PP-OCRv5_mobile_rec"


@dataclass(frozen=True)
class PaddleCtcInference:
    """Pre-decode output from Paddle's CTC recognizer for one line image."""

    source_image: Path
    original_width: int
    original_height: int
    recognizer_width: int
    recognizer_height: int
    valid_width: int
    character_list: list[str]
    ctc_values: list[list[float]]
    ctc_value_representation: str
    paddle_text: str
    paddle_score: float
    coordinate_map: CoordinateMap
    model_name: str
    model_dir: Path
    dictionary_sha256: str


class PaddleCtcAdapter:
    """Adapter for PaddleOCR 3.7/PaddleX's direct recognition predictor."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        try:
            from paddleocr import TextRecognition
        except ImportError as error:
            raise RuntimeError(
                "PaddleOCR is required. Run this utility with .venv-paddle."
            ) from error

        self.model = TextRecognition(model_name=model_name)
        self.predictor = self.model.paddlex_predictor
        if type(self.predictor).__name__ != "TextRecRunnerPredictor":
            raise RuntimeError(
                "The installed Devanagari recognizer did not resolve to the expected "
                "PaddleX CTC runner. Refusing to guess where CTC values are exposed."
            )
        self.model_name = model_name
        self.model_dir = Path(self.predictor._model_dir).resolve()

    def infer_line(self, image_path: Path) -> PaddleCtcInference:
        source_image = image_path.resolve()
        raw_images = self.predictor.pre_tfs["Read"](imgs=[str(source_image)])
        image = raw_images[0]
        original_height, original_width = map(int, image.shape[:2])

        resized_images = self.predictor.pre_tfs["ReisizeNorm"](imgs=raw_images)
        batch = self.predictor.pre_tfs["ToBatch"](imgs=resized_images)
        outputs = self.predictor.runner(x=batch)
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise RuntimeError("Paddle recognizer did not return a CTC output sequence.")
        ctc_output = np.asarray(outputs[0])
        if ctc_output.ndim != 3 or ctc_output.shape[0] != 1:
            raise RuntimeError(
                "Expected one CTC tensor shaped [1, timesteps, classes], got "
                f"{tuple(ctc_output.shape)}."
            )

        character_list = list(self.predictor.post_op.character)
        if ctc_output.shape[2] != len(character_list):
            raise RuntimeError(
                "CTC class count does not match Paddle's CTC dictionary: "
                f"{ctc_output.shape[2]} != {len(character_list)}."
            )
        posteriors: list[list[float]] = []
        representations: set[str] = set()
        for timestep in ctc_output[0]:
            posterior, representation = normalize_ctc_scores(timestep.astype(float).tolist())
            posteriors.append(posterior)
            representations.add(representation)
        if len(representations) != 1:
            raise RuntimeError("CTC output mixed logits and probability-like rows.")

        paddle_texts, paddle_scores = self.predictor.post_op(outputs)
        paddle_text = str(paddle_texts[0])
        paddle_score = float(paddle_scores[0])
        recognizer_height = int(batch[0].shape[2])
        recognizer_width = int(batch[0].shape[3])
        valid_width = self._valid_width(original_width, original_height, recognizer_height, recognizer_width)
        dictionary_json = "\n".join(character_list).encode("utf-8")
        return PaddleCtcInference(
            source_image=source_image,
            original_width=original_width,
            original_height=original_height,
            recognizer_width=recognizer_width,
            recognizer_height=recognizer_height,
            valid_width=valid_width,
            character_list=character_list,
            ctc_values=posteriors,
            ctc_value_representation=representations.pop(),
            paddle_text=paddle_text,
            paddle_score=paddle_score,
            coordinate_map=CoordinateMap(
                original_width=original_width,
                original_height=original_height,
                recognizer_width=recognizer_width,
                recognizer_height=recognizer_height,
                valid_width=valid_width,
                timestep_count=len(posteriors),
            ),
            model_name=self.model_name,
            model_dir=self.model_dir,
            dictionary_sha256=hashlib.sha256(dictionary_json).hexdigest(),
        )

    @staticmethod
    def ctc_text(inference: PaddleCtcInference) -> str:
        indices = [int(np.argmax(timestep)) for timestep in inference.ctc_values]
        return "".join(
            inference.character_list[index]
            for index in ctc_collapse(indices)
        )

    @staticmethod
    def _valid_width(
        original_width: int,
        original_height: int,
        recognizer_height: int,
        recognizer_width: int,
    ) -> int:
        resized_width = int(np.ceil(recognizer_height * original_width / original_height))
        return min(resized_width, recognizer_width)