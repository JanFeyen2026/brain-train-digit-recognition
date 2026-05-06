from __future__ import annotations

"""
Trainer for expanded-vocabulary mixed-feedback runs.

This trainer is a specialized extension of AdapterMixedFeedbackTrainer.

Why it exists:
- the primary benchmark datasets usually only contain digit labels 0-9
- the project may later expand to symbols such as:
  - "-"
  - "."
  - "/"
- feedback data may already use the expanded vocabulary

This trainer forces both the primary bundle and feedback bundle to acknowledge
the active config vocabulary so the training/reporting pipeline stays aligned.
"""

from recognition.datasets.base import DatasetBundle
from training.mixed_feedback_trainer import AdapterMixedFeedbackTrainer


class ExpandedVocabTrainer(AdapterMixedFeedbackTrainer):
    """
    Mixed-feedback trainer that uses the config's expanded class-label vocabulary.
    """

    @property
    def trainer_name(self) -> str:
        """Human-readable trainer name."""
        return f"{self.primary_adapter.name}_expanded_vocab_trainer"

    def load_primary_bundle(self) -> DatasetBundle:
        """
        Load the primary dataset bundle and align its class labels with the
        active config vocabulary.

        This is especially useful when the base dataset is digits-only but the
        project is preparing for a broader vocabulary.
        """
        bundle = super().load_primary_bundle()
        bundle.class_labels = self.config.class_labels
        return bundle

    def load_feedback_bundle(self) -> DatasetBundle:
        """
        Load the feedback dataset bundle and align its class labels with the
        active config vocabulary.
        """
        bundle = super().load_feedback_bundle()
        bundle.class_labels = self.config.class_labels
        return bundle