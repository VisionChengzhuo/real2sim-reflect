"""Register the project's Qwen template without replacing Swift's trainer or optimizer."""

from dataclasses import replace

from swift.template.register import TEMPLATE_MAPPING, register_template
from swift.template.templates.qwen import Qwen3_8Template

from real2sim_reflect.labels import apply_mask


class ReflectTemplate(Qwen3_8Template):
    def _encode(self, inputs):
        row = super()._encode(inputs)
        if self.is_training and row.get("labels") is not None:
            apply_mask(row, self.tokenizer, balanced=self.template_meta.template_type == "reflect_qwen_s2")
        return row


for name in ("reflect_qwen", "reflect_qwen_s2"):
    register_template(
        replace(TEMPLATE_MAPPING["qwen3_8"], template_type=name, template_cls=ReflectTemplate)
    )
