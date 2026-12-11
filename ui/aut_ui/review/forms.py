import json

from django import forms

from ai_udf_transpile.review import SCOPE_CODE, SCOPE_TESTS, validate_annotations


class DecisionForm(forms.Form):
    """Digests are those of the page the reviewer was shown, never re-read at POST."""

    decision = forms.ChoiceField(choices=[("approve", "approve"), ("reject", "reject")])
    scope = forms.ChoiceField(choices=[(SCOPE_TESTS, SCOPE_TESTS), (SCOPE_CODE, SCOPE_CODE)])
    payload_digest = forms.CharField(max_length=64)
    test_digest = forms.CharField(max_length=64, required=False)
    reason = forms.CharField(max_length=2000, required=False)


class AnnotateForm(forms.Form):
    annotations = forms.CharField(required=False)
    pin = forms.BooleanField(required=False)
    samples_digest = forms.CharField(max_length=64, required=False)
    annotation_id = forms.CharField(max_length=32, required=False)

    def __init__(self, *args, row, **kwargs):
        super().__init__(*args, **kwargs)
        self.row = row

    def clean_annotations(self):
        text = self.cleaned_data["annotations"].strip()
        try:
            data = json.loads(text) if text else {}
            return validate_annotations(data, self.row.param_names, self.row.input_types)
        except ValueError as exc:  # AnnotationError and JSONDecodeError
            raise forms.ValidationError(str(exc)) from exc
