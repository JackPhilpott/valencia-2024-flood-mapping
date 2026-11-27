from vfm import settings


def test_parse_env_file_ignores_comments_and_quotes():
    text = "# comment\n\nEE_PROJECT='my-proj'\nexport OTHER = x\nnot a pair\n"
    assert settings.parse_env_file(text) == {"EE_PROJECT": "my-proj", "OTHER": "x"}


def test_rules_hash_changes_only_with_rule_sections():
    cfg = settings.load_config()
    h = settings.rules_hash(cfg)
    cfg["paths"]["outputs"] = "elsewhere"
    assert settings.rules_hash(cfg) == h
    cfg["detection"]["post_db_max"] = -16.0
    assert settings.rules_hash(cfg) != h


def test_config_has_three_references_and_study_area_groups():
    cfg = settings.load_config()
    assert len(cfg["validation"]["products"]) == 3
    assert set(cfg["study_area"]["groups"]) == {"horta_sud", "albufera_park", "lower_magro"}
    assert len(cfg["study_area"]["groups"]["horta_sud"]) == 20
    assert len(cfg["study_area"]["groups"]["albufera_park"]) == 13
