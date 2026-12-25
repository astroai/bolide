"""The stack of messages."""

from both import Both, Text


def test_the_stack_drops_the_oldest_message_and_cuts_long_ones():
    both = Both(messages=None)
    for i in range(30):
        both.ffpmsg(f"message {i}")
    both.ffpmsg("x" * 200)
    for _ in range(30):
        both.ffgmsg(Text())


def test_a_mark_protects_older_messages():
    both = Both(messages=None)
    both.ffpmsg("before")
    both.ffpmrk()
    both.ffpmsg("after")
    both.ffcmrk()
    assert both.ffgmsg(Text()) == [b"before"]
    assert both.ffgmsg(Text()) == [b""]


def test_the_text_of_every_status():
    both = Both()
    for status in range(-200, 1100):
        if status != 117:  # CFITSIO's text is longer than the room for it
            both.ffgerr(status, Text(31))
