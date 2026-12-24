import dataclasses
import math
import threading

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from fedderm import data, privacy, server, training
from fedderm.hospital import take_part
from fedderm.messages import pack, unpack
from fedderm.metrics import report
from fedderm.model import Head, get_weights, new_head, set_weights

rng = np.random.default_rng(0)


def fake_rows(n=60, inputs=12, lesions=None):
    y = torch.from_numpy(rng.integers(0, 8, n))
    x = torch.from_numpy(rng.normal(size=(n, inputs)).astype(np.float32))
    x[torch.arange(n), y] += 3
    return data.Rows(x, y, np.array(lesions if lesions is not None else [f"L{i}" for i in range(n)]))


def fake_table(n=3000):
    lesion = rng.integers(0, n // 2, n)
    label, hospital = lesion % 8, lesion % 6
    return data.Table(rng.normal(size=(n, 4)), label, hospital, lesion.astype(str),
                      np.where(rng.random(n) < 0.2, "test", "train"))


# Data
def test_clean_split_keeps_every_lesion_on_one_side():
    table = fake_table()
    part = data.clean_split(table)
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        assert not data.shared_lesions(table, part, a, b).any()
    assert data.shared_lesions(table, data.original_split(table)).mean() > 0.4
    assert (part == "test").mean() == pytest.approx(0.2, abs=0.03)
    for h in range(6):  # every hospital has test images
        assert ((part == "test") & (table.hospital == h)).sum() > 50


def test_original_split_never_moves_test_images():
    table = fake_table()
    part = data.original_split(table)
    assert ((part == "test") == (table.original_split == "test")).all()
    assert (part == "val").any()


# Training
def test_weights_survive_a_round_trip():
    model = new_head(0, 12)
    weights = get_weights(model)
    assert torch.equal(get_weights(set_weights(new_head(1, 12), weights)), weights)


def test_one_hospital_and_one_step_of_everything_equals_plain_gradient_descent():
    rows = fake_rows()
    method = training.Method("x", lr=0.1, batch=60, rounds=1, weight_decay=0)
    model = Head(12, dropout=0.0)
    before = get_weights(model)
    loss = torch.nn.functional.cross_entropy(model(rows.x), rows.y)
    grads = torch.autograd.grad(loss, list(model.parameters()))
    expected = before - 0.1 * torch.cat([g.reshape(-1) for g in grads])
    assert torch.allclose(training.run(model, [rows], method), expected, atol=1e-6)


def test_bigger_hospitals_count_for_more():
    hospitals = [fake_rows(90), fake_rows(30)]
    method = training.Method("x", rounds=1)
    model = Head(12, dropout=0.0)
    start = get_weights(model)
    alone = [training.train_locally(model, start, h, method, torch.Generator().manual_seed(1009 * 0 + i))[0]
             for i, h in enumerate(hospitals)]
    together = training.run(set_weights(model, start), hospitals, method)
    assert torch.allclose(together, 0.75 * alone[0] + 0.25 * alone[1], atol=1e-6)


def test_fedprox_stays_closer_to_the_shared_model():
    rows, model = fake_rows(), Head(12, dropout=0.0)
    start = get_weights(model)
    moved = [(training.train_locally(model, start, rows, training.Method("x", mu=mu, epochs=5),
                                     torch.Generator().manual_seed(0))[0] - start).norm() for mu in (0, 5)]
    assert moved[1] < moved[0]


def test_scaffold_corrections_cancel_out_over_all_hospitals():
    rows, model = fake_rows(), Head(12, dropout=0.0)
    start = get_weights(model)
    method = training.Method("x", rounds=3, batch=60)
    # Two hospitals with the same images have nothing to correct.
    plain = training.run(set_weights(model, start), [rows, rows], method)
    corrected = training.run(set_weights(model, start), [rows, rows], dataclasses.replace(method, scaffold=True))
    assert torch.allclose(plain, corrected, atol=1e-5)


def test_offsets_protect_classes_that_a_hospital_has_never_seen():
    offsets = training.class_offsets(torch.tensor([1] * 94 + [0] * 6), 1.0)
    assert offsets[1] == pytest.approx(math.log(0.94), abs=1e-3)
    assert offsets[2] < -10


def test_report_weighs_rare_diagnoses_equally():
    labels = np.array([0] * 2 + [1] * 98)
    chance = np.zeros((100, 8))
    chance[:, 1] = 1
    result = report(labels, chance)
    assert result["accuracy"] == 0.98 and result["balanced_accuracy"] == 0.5 and result["melanoma_recall"] == 0


# Differential privacy
def test_epsilon_matches_the_known_formula_without_sampling():
    # Best over whole orders of a/(2 s^2) + log(1-1/a) - (log d + log a)/(a-1)
    expected = min(a / 50 + math.log1p(-1 / a) - (math.log(1e-5) + math.log(a)) / (a - 1) for a in range(2, 129))
    assert privacy.epsilon(5, 1, 1, 1e-5) == pytest.approx(expected)


def test_epsilon_moves_the_right_way():
    base = privacy.epsilon(1.0, 0.01, 1000, 1e-5)
    assert base == pytest.approx(2.108, abs=0.01)  # what Opacus 1.x computes for the same setting
    assert privacy.epsilon(2.0, 0.01, 1000, 1e-5) < base < privacy.epsilon(1.0, 0.02, 1000, 1e-5)
    assert privacy.epsilon(0, 0.01, 1, 1e-5) == math.inf
    assert privacy.epsilon(privacy.noise_for(3, 0.02, 500, 1e-5), 0.02, 500, 1e-5) <= 3


def private_step(rows, **options):
    settings = dict(steps=1, lesions_per_step=10**6, noise=0, clip=1e9, lr=1.0, offsets=torch.zeros(8),
                    generator=torch.Generator().manual_seed(0)) | options
    start = get_weights(new_head(0, 12, hidden=0))
    return start, privacy.train_privately(start, rows, **settings)


def test_private_step_without_limits_is_plain_gradient_descent():
    rows, model = fake_rows(), new_head(0, 12, hidden=0)
    loss = torch.nn.functional.cross_entropy(model(rows.x), rows.y)
    grads = torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, list(model.parameters()))])
    start, after = private_step(rows)
    assert torch.allclose(after, start - grads, atol=1e-5)


def test_one_lesion_can_not_move_the_model_further_than_the_limit():
    # A lesion with 30 pictures still counts once.
    start, after = private_step(fake_rows(30, lesions=["same"] * 30), clip=0.5)
    assert (after - start).norm() == pytest.approx(0.5, abs=1e-4)


# Secure aggregation
def test_server_learns_the_sum_and_nothing_else():
    keys = {h: privacy.new_key() for h in range(4)}
    public = {h: k[1] for h, k in keys.items()}
    updates = [rng.normal(size=1000) for _ in keys]
    hidden = [privacy.hide(updates[h], h, keys[h][0], public, 0) for h in keys]
    assert np.allclose(privacy.reveal_sum(hidden), sum(updates), atol=1e-8)
    alone = privacy.reveal_sum(hidden[:1])
    assert abs(np.corrcoef(alone, updates[0])[0, 1]) < 0.1
    missing_one = privacy.reveal_sum(hidden[:3])
    assert np.abs(missing_one).mean() > 1e6
    again = privacy.hide(updates[0], 0, keys[0][0], public, 1)
    assert (again != hidden[0]).all()  # new masks every round


# Server and hospitals
TOKENS = {0: "a" * 8, 1: "b" * 8, 2: "c" * 8}


def client_for(app, hospital):
    return TestClient(app, headers={"Authorization": f"Bearer {TOKENS[hospital]}"})


def test_real_requests_give_the_same_model_as_the_simulation():
    hospitals = [fake_rows(n, 1536) for n in (80, 50, 30)]
    method = dataclasses.replace(training.METHODS["FedAvg + adjusted"], rounds=3)
    app = server.create_app(TOKENS, rounds=3)
    results = {}
    threads = [threading.Thread(target=lambda h=h: results.update(
        {h: take_part(client_for(app, h), h, hospitals[h], method, pause=0.01)})) for h in TOKENS]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(results) == 3
    assert torch.equal(results[0], results[1]) and torch.equal(results[0], results[2])
    simulated = training.run(new_head(0), hospitals, method)
    assert torch.allclose(results[0], simulated, atol=1e-4)


def test_server_refuses_strangers_and_bad_updates():
    app = server.create_app(TOKENS, rounds=1)
    stranger = TestClient(app, headers={"Authorization": "Bearer nope"})
    assert stranger.get("/weights").status_code == 401
    assert TestClient(app).get("/plan").status_code == 422
    clients = [client_for(app, h) for h in TOKENS]
    good = pack(np.zeros(len(get_weights(new_head(0))), np.uint64))
    assert clients[0].post("/updates/0", content=good).status_code == 409  # not everyone has joined
    for c in clients:
        body = {"public_key": privacy.new_key()[1], "images": 10}
        assert c.post("/join", json=body).status_code == 204
    assert clients[0].post("/join", json=body).status_code == 409  # somebody else's key
    assert clients[0].post("/updates/0", content=b"junk").status_code == 400
    assert clients[0].post("/updates/0", content=pack(np.zeros(3, np.uint64))).status_code == 400
    assert clients[0].post("/updates/1", content=good).status_code == 409
    assert clients[0].post("/updates/0", content=good).status_code == 204
    assert clients[0].post("/updates/0", content=good).status_code == 409  # twice
    assert "fedderm_updates_total" in clients[0].get("/metrics").text


def test_messages_never_unpickle():
    import pickle
    with pytest.raises(ValueError):
        unpack(pickle.dumps([1]), np.float32, 1)
    assert unpack(pack(np.ones(3, np.float32)), np.float32, 3).tolist() == [1, 1, 1]


@pytest.mark.parametrize("text", ["", "0:a,1:b", "0:a,1:a,2:b", "0:a,1:,2:b"])
def test_at_least_three_hospitals_with_their_own_secrets(text):
    with pytest.raises(ValueError):
        server.read_tokens(text)
