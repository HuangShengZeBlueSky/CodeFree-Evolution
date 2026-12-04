"""Distinguish recoverable provider outages from invalid requests and study failures."""


class ProviderOutage(RuntimeError):
    pass


def retryable(status, title="", details=""):
    text = (title + " " + details).lower()
    if status in (400, 401, 402, 403, 404) or any(
        x in text
        for x in (
            "insufficient_quota",
            "billing_hard_limit",
            "authenticationerror",
            "permissiondeniederror",
        )
    ):
        return False
    if title.lower() in (
        "timeout",
        "pooltimeout",
        "writetimeout",
        "connecttimeout",
        "overloadederror",
        "anthropictimeouterror",
        "anthropicconnectionerror",
        "anthropicratelimiterror",
    ):
        return True
    return status in (408, 429, 500, 502, 503, 504) or any(
        x in text
        for x in (
            "upstream_saturated",
            "ratelimiterror",
            "apitimeouterror",
            "apiconnectionerror",
            "internalservererror",
            "remoteprotocolerror",
            "connecterror",
            "readtimeout",
            "connection error",
            "upstream_unavailable",
            "serviceunavailableerror",
            "badgatewayerror",
        )
    )
