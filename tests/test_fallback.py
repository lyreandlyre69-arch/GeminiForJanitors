from typing import Any

import httpx2
import pytest
from httpx2 import ReadTimeout
from pytest_mock import MockerFixture

from gfjproxy.handlers import (
    _fallback_chain,
    _fallback_keys,
    _should_fallback,
    handle_chat_message,
    handle_proxy_test,
)
from gfjproxy.models import JaiMessage, JaiRequest, JaiResult
from gfjproxy.utils import ResponseHelper
from gfjproxy.xuiduser import XUID, LocalUserStorage, UserSettings

################################################################################

API_KEY = "AIzaAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
API_KEY_2 = "AIzaBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"
API_KEY_3 = "AIzaCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"

CHAIN = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"]


def make_mock_response(text: str) -> dict[str, Any]:
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def make_http_error(code: int, status: str, message: str) -> httpx2.HTTPStatusError:
    req = httpx2.Request("POST", "https://generativelanguage.googleapis.com/")
    resp = httpx2.Response(
        code,
        json={"error": {"code": code, "message": message, "status": status}},
        request=req,
    )
    return httpx2.HTTPStatusError(f"HTTP {code}", request=req, response=resp)


def make_blocked_response() -> dict[str, Any]:
    return {"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}


RATE_LIMITED = make_http_error(
    429, "RESOURCE_EXHAUSTED", "You exceeded your current quota"
)

OVERLOADED = make_http_error(503, "UNAVAILABLE", "The model is overloaded")

BAD_KEY = make_http_error(400, "INVALID_ARGUMENT", "API key not valid")


@pytest.fixture(autouse=True)
def no_retry_delay(mocker: MockerFixture):
    mocker.patch("gfjproxy.handlers.RETRY_DELAY", 0)


@pytest.fixture(autouse=True)
def no_min_reply_words(mocker: MockerFixture):
    # Most tests use short mock replies; the minimum is tested on its own below.
    mocker.patch("gfjproxy.handlers.MIN_REPLY_WORDS", 0)


def run_chat(
    mocker: MockerFixture,
    side_effects: list[Any],
    *,
    api_keys: list[str] | None = None,
    fallback: list[str] | None = None,
    saved_fallback: list[str] | None = None,
    message: str = "Hello",
) -> tuple[ResponseHelper, Any]:
    """Runs a chat message with one mocked provider response per attempt."""

    mock_post = mocker.patch("gfjproxy.providers.gemini.http_client.post")

    responses = []
    for effect in side_effects:
        if isinstance(effect, Exception):
            responses.append(effect)
            continue
        mock_response = mocker.Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = effect
        mock_response.raise_for_status.return_value = None
        responses.append(mock_response)

    mock_post.side_effect = responses

    user = UserSettings(LocalUserStorage(), XUID("john", "smith"))
    if saved_fallback is not None:
        user.fallback = saved_fallback

    jai_req = JaiRequest(
        api_key=(api_keys or [API_KEY])[0],
        api_keys=api_keys or [API_KEY],
        models={"google": "gemini-2.5-flash"},
        quiet=True,
        quiet_commands=True,
        messages=[JaiMessage.parse({"role": "user", "content": message})],
    )
    if fallback is not None:
        jai_req.fallback = fallback

    response = handle_chat_message(user, jai_req, ResponseHelper())

    return response, mock_post


################################################################################


def test_should_fallback_on_transient_errors():
    assert _should_fallback(JaiResult(504, "Gateway Timeout"))
    assert _should_fallback(JaiResult(503, "Overloaded"))
    assert _should_fallback(JaiResult(429, "Quota"))
    assert _should_fallback(JaiResult(502, "Response blocked/empty due to SAFETY."))


def test_should_not_fallback_on_user_errors():
    assert not _should_fallback(JaiResult(400, "API key not valid"))
    assert not _should_fallback(JaiResult(401, "Unauthorized"))
    assert not _should_fallback(JaiResult(404, "Invalid/unsupported model"))


def test_chain_keeps_order_and_drops_other_providers():
    provider, chain = _fallback_chain(
        API_KEY,
        [
            "gemini-3.8-flash",
            "deepseek-chat",  # different provider, must be dropped
            "gemini-3.7-flash",
            "gemini-3.8-flash",  # duplicate, must be dropped
        ],
    )
    assert provider == "google"
    assert chain == ["gemini-3.8-flash", "gemini-3.7-flash"]


def test_chain_empty_without_fallback():
    assert _fallback_chain(API_KEY, []) == ("", [])


################################################################################


def test_first_model_answers_without_a_note(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [make_mock_response("Bot response.")],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert response.message == "Bot response."
    assert mock_post.call_count == 1


def test_falls_back_to_second_model(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [ReadTimeout(""), make_mock_response("Bot response.")],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert mock_post.call_count == 2
    assert "Bot response." in response.message
    assert "gemini-3.8-flash" in response.message
    assert "gemini-3.7-flash" in response.message

    # The second model must be the one that was actually asked
    assert "gemini-3.7-flash" in mock_post.call_args_list[1].args[0]


def test_falls_back_twice_to_the_last_model(mocker: MockerFixture):
    # 3.8 is rate limited on the only key, 3.7 stays overloaded after its retry
    response, mock_post = run_chat(
        mocker,
        [RATE_LIMITED, OVERLOADED, OVERLOADED, make_mock_response("Bot response.")],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert mock_post.call_count == 4
    assert "gemini-3.7-flash" in mock_post.call_args_list[2].args[0]
    assert "gemini-3.6-flash" in mock_post.call_args_list[3].args[0]


def test_blocked_response_retries_the_same_model_once_with_one_key(
    mocker: MockerFixture,
):
    response, mock_post = run_chat(
        mocker,
        [make_blocked_response(), make_mock_response("Bot response.")],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert response.message == "Bot response."  # no downgrade note
    assert mock_post.call_count == 2
    assert "gemini-3.8-flash" in mock_post.call_args_list[1].args[0]


def test_falls_back_after_blocked_response_retry_fails(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [
            make_blocked_response(),
            make_blocked_response(),
            make_mock_response("Bot response."),
        ],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert mock_post.call_count == 3
    assert "gemini-3.8-flash" in mock_post.call_args_list[1].args[0]
    assert "gemini-3.7-flash" in mock_post.call_args_list[2].args[0]


def test_all_models_failing_asks_to_try_again(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [RATE_LIMITED, OVERLOADED, OVERLOADED, ReadTimeout("")],
        fallback=CHAIN,
    )

    assert response.status != 200
    assert mock_post.call_count == 4
    assert "Please try again." in response.message
    for model in CHAIN:
        assert model in response.message


def test_user_errors_stop_the_chain(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [BAD_KEY, make_mock_response("Never reached.")],
        fallback=CHAIN,
    )

    assert response.status == 400
    assert mock_post.call_count == 1


def test_saved_chain_is_applied_without_a_command(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [ReadTimeout(""), make_mock_response("Bot response.")],
        saved_fallback=CHAIN,
    )

    assert response.status == 200
    assert mock_post.call_count == 2


def test_no_chain_means_a_single_attempt(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [ReadTimeout(""), make_mock_response("Never reached.")],
    )

    assert response.status == 504
    assert mock_post.call_count == 1


################################################################################


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("//fallback gemini-3.8-flash, gemini-3.7-flash", CHAIN[:2]),
        ("//fallback gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash", CHAIN),
        ("//fallback GEMINI-3.8-FLASH, Gemini-3.7-Flash", CHAIN[:2]),
        ("Hi //fallback gemini-3.8-flash, gemini-3.7-flash", CHAIN[:2]),
    ],
)
def test_fallback_command_sets_the_chain(message: str, expected: list[str]):
    commands, _ = JaiMessage.parse({"role": "user", "content": message}).commands, None

    user = UserSettings(LocalUserStorage(), XUID("john", "smith"))
    jai_req = JaiRequest(quiet_commands=True)
    response = ResponseHelper()

    assert len(commands) == 1
    commands[0](user, jai_req, response)

    assert user.fallback == expected
    assert jai_req.fallback == expected


def test_fallback_command_off_clears_the_chain():
    user = UserSettings(LocalUserStorage(), XUID("john", "smith"))
    user.fallback = CHAIN

    message = JaiMessage.parse({"role": "user", "content": "//fallback off"})
    jai_req = JaiRequest(quiet_commands=True)

    message.commands[0](user, jai_req, ResponseHelper())

    assert user.fallback == []
    assert jai_req.fallback == []


def test_fallback_command_does_not_eat_the_message():
    message = JaiMessage.parse(
        {
            "role": "user",
            "content": "//fallback gemini-3.8-flash, gemini-3.7-flash\nHello there",
        }
    )

    assert message.commands[0].args == "gemini-3.8-flash, gemini-3.7-flash"
    assert message.content.strip() == "Hello there"


def test_fallback_command_rejects_a_single_model():
    from gfjproxy.commands import CommandError

    message = JaiMessage.parse(
        {"role": "user", "content": "//fallback gemini-3.8-flash"}
    )
    jai_req = JaiRequest(quiet_commands=True)

    with pytest.raises(CommandError):
        message.commands[0](
            UserSettings(LocalUserStorage(), XUID("john", "smith")),
            jai_req,
            ResponseHelper(),
        )


################################################################################


def used_key(mock_post: Any, call: int) -> str:
    return mock_post.call_args_list[call].kwargs["headers"]["x-goog-api-key"]


def test_keys_start_with_this_requests_key_and_keep_rotation_order():
    jai_req = JaiRequest(
        api_key=API_KEY_2,
        api_keys=[API_KEY, API_KEY_2, "deepseek/sk-other", API_KEY_3, API_KEY_2],
    )

    assert _fallback_keys(jai_req, "google") == [API_KEY_2, API_KEY_3, API_KEY]


def test_rate_limit_tries_the_same_model_on_the_next_key(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [RATE_LIMITED, make_mock_response("Bot response.")],
        api_keys=[API_KEY, API_KEY_2],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert response.message == "Bot response."  # no downgrade note
    assert mock_post.call_count == 2
    assert "gemini-3.8-flash" in mock_post.call_args_list[1].args[0]
    assert used_key(mock_post, 0) == API_KEY
    assert used_key(mock_post, 1) == API_KEY_2


def test_downgrades_only_after_every_key_is_rate_limited(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [RATE_LIMITED, RATE_LIMITED, RATE_LIMITED, make_mock_response("Bot response.")],
        api_keys=[API_KEY, API_KEY_2, API_KEY_3],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert mock_post.call_count == 4
    for call in range(3):
        assert "gemini-3.8-flash" in mock_post.call_args_list[call].args[0]
    assert "gemini-3.7-flash" in mock_post.call_args_list[3].args[0]
    assert used_key(mock_post, 3) == API_KEY
    assert "gemini-3.8-flash` failed (429)" in response.message


def test_overload_retries_the_same_model_once(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [OVERLOADED, make_mock_response("Bot response.")],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert response.message == "Bot response."
    assert mock_post.call_count == 2
    assert "gemini-3.8-flash" in mock_post.call_args_list[1].args[0]


def test_timeout_moves_to_the_next_model_without_trying_other_keys(
    mocker: MockerFixture,
):
    response, mock_post = run_chat(
        mocker,
        [ReadTimeout(""), make_mock_response("Bot response.")],
        api_keys=[API_KEY, API_KEY_2],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert mock_post.call_count == 2
    assert "gemini-3.7-flash" in mock_post.call_args_list[1].args[0]


def test_chain_stops_when_out_of_time(mocker: MockerFixture):
    mocker.patch("gfjproxy.handlers.CHAIN_TIME_BUDGET", -1)

    response, mock_post = run_chat(
        mocker,
        [ReadTimeout(""), make_mock_response("Never reached.")],
        fallback=CHAIN,
    )

    assert response.status != 200
    assert mock_post.call_count == 1
    assert "ran out of time" in response.message


def test_blocked_response_tries_the_same_model_on_the_next_key(
    mocker: MockerFixture,
):
    response, mock_post = run_chat(
        mocker,
        [make_blocked_response(), make_mock_response("Bot response.")],
        api_keys=[API_KEY, API_KEY_2],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert response.message == "Bot response."
    assert mock_post.call_count == 2
    assert "gemini-3.8-flash" in mock_post.call_args_list[1].args[0]
    assert used_key(mock_post, 1) == API_KEY_2


def test_every_model_is_tried_on_every_key_in_order(mocker: MockerFixture):
    response, mock_post = run_chat(
        mocker,
        [
            OVERLOADED,
            make_blocked_response(),
            RATE_LIMITED,
            RATE_LIMITED,
            OVERLOADED,
            make_mock_response("Bot response."),
        ],
        api_keys=[API_KEY, API_KEY_2, API_KEY_3],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert mock_post.call_count == 6
    expected = [
        ("gemini-3.8-flash", API_KEY),
        ("gemini-3.8-flash", API_KEY_2),
        ("gemini-3.8-flash", API_KEY_3),
        ("gemini-3.7-flash", API_KEY),
        ("gemini-3.7-flash", API_KEY_2),
        ("gemini-3.7-flash", API_KEY_3),
    ]
    for call, (model, key) in enumerate(expected):
        assert model in mock_post.call_args_list[call].args[0]
        assert used_key(mock_post, call) == key
    assert "gemini-3.8-flash` failed" in response.message


################################################################################

LONG_REPLY = " ".join(["word"] * 200)
SHORT_REPLY = " ".join(["word"] * 199)


def test_short_reply_tries_the_next_key_then_the_next_model(mocker: MockerFixture):
    mocker.patch("gfjproxy.handlers.MIN_REPLY_WORDS", 200)

    response, mock_post = run_chat(
        mocker,
        [
            make_mock_response(SHORT_REPLY),
            make_mock_response(SHORT_REPLY),
            make_mock_response(LONG_REPLY),
        ],
        api_keys=[API_KEY, API_KEY_2],
        fallback=CHAIN,
    )

    assert response.status == 200
    assert LONG_REPLY in response.message
    assert mock_post.call_count == 3
    assert "gemini-3.8-flash" in mock_post.call_args_list[1].args[0]
    assert used_key(mock_post, 1) == API_KEY_2
    assert "gemini-3.7-flash" in mock_post.call_args_list[2].args[0]
    assert "gemini-3.8-flash` failed (502)" in response.message


def test_reply_of_exactly_the_minimum_is_sent(mocker: MockerFixture):
    mocker.patch("gfjproxy.handlers.MIN_REPLY_WORDS", 200)

    response, mock_post = run_chat(
        mocker, [make_mock_response(LONG_REPLY)], fallback=CHAIN
    )

    assert response.status == 200
    assert mock_post.call_count == 1


def test_short_replies_from_every_model_are_never_sent(mocker: MockerFixture):
    mocker.patch("gfjproxy.handlers.MIN_REPLY_WORDS", 200)

    response, mock_post = run_chat(
        mocker,
        [make_mock_response(SHORT_REPLY)] * 6,
        fallback=CHAIN,
    )

    assert response.status != 200
    assert mock_post.call_count == 6  # each model, retried once on the one key
    assert SHORT_REPLY not in response.message
    assert "too short (199 words" in response.message


def test_proxy_test_ignores_the_minimum(mocker: MockerFixture):
    mocker.patch("gfjproxy.handlers.MIN_REPLY_WORDS", 200)
    mock_post = mocker.patch("gfjproxy.providers.gemini.http_client.post")
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = make_mock_response("TEST")
    mock_response.raise_for_status.return_value = None
    mock_post.return_value = mock_response

    user = UserSettings(LocalUserStorage(), XUID("john", "smith"))
    jai_req = JaiRequest(
        api_key=API_KEY,
        api_keys=[API_KEY],
        models={"google": "gemini-2.5-flash"},
        fallback=CHAIN,
        messages=[JaiMessage.parse({"role": "user", "content": "Just say TEST"})],
    )

    response = handle_proxy_test(user, jai_req, ResponseHelper())

    assert response.status == 200
    assert mock_post.call_count == 1
