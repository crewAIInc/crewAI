from crewai.events.base_events import BaseEvent
from crewai.events.utils.handlers import is_call_handler_safe


def test_keyword_only_parameter_does_not_receive_state() -> None:
    calls: list[tuple[object, BaseEvent, str]] = []

    def handler(source: object, event: BaseEvent, *, tag: str = "default") -> None:
        calls.append((source, event, tag))

    event = BaseEvent(type="test")
    error = is_call_handler_safe(handler, "src", event, state="state")

    assert error is None
    assert calls == [("src", event, "default")]
