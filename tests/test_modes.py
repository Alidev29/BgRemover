from bgremover.modes import LABELS, MENU_ORDER, MODEL_FILES, SETTINGS, Mode


def test_menu_has_four_distinct_modes():
    assert len(MENU_ORDER) == 4 and len(set(MENU_ORDER)) == 4
    assert MENU_ORDER == [Mode.ACCURATE, Mode.MAX, Mode.LOGO, Mode.FAST]


def test_settings_reference_known_models():
    for m in Mode:
        assert SETTINGS[m].model is None or SETTINGS[m].model in MODEL_FILES


def test_labels():
    assert LABELS[Mode.FAST] == "سريع"
    assert set(LABELS) == set(Mode)


def test_fast_uses_isnet():
    assert SETTINGS[Mode.FAST].model == "isnet-general"
    assert MODEL_FILES["isnet-general"] == "isnet-general-use.onnx"


def test_cpu_is_default_until_directml_is_benchmarked():
    from bgremover.modes import PROVIDER_PREFERENCE

    assert all(v == ["CPUExecutionProvider"] for v in PROVIDER_PREFERENCE.values())
