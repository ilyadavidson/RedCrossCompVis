from fakes import FakeKobo, fake_services, good_photo

from damage_classifier.adapters.model_file import TrainedModel, save_model
from damage_classifier.api.dependencies import use_newest_model


def model(version: str) -> TrainedModel:
    return TrainedModel(version=version, embedding_model="same-image-model", classifier=None)


def test_service_switches_to_a_model_saved_after_startup(tmp_path):
    services = fake_services(FakeKobo(good_photo()))
    services.settings.models_dir = tmp_path
    services.model = model("2026-12-01T000000-old")
    embedder = services.embedder

    save_model(model("2026-12-02T000000-new"), tmp_path)
    use_newest_model(services)

    assert services.model.version == "2026-12-02T000000-new"
    assert services.embedder is embedder  # same image model, so not reloaded


def test_service_keeps_its_model_when_nothing_is_newer(tmp_path):
    services = fake_services(FakeKobo(good_photo()))
    services.settings.models_dir = tmp_path
    current = model("2026-12-01T000000-current")
    services.model = current
    save_model(current, tmp_path)

    use_newest_model(services)

    assert services.model is current
