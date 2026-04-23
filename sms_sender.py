import os

from twilio.rest import Client


def send_sms(phone, fine):
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    from_phone = os.getenv("TWILIO_FROM_PHONE")

    if not account_sid or not auth_token or not from_phone:
        print(
            "SMS not sent. Set TWILIO_ACCOUNT_SID, "
            "TWILIO_AUTH_TOKEN, and TWILIO_FROM_PHONE."
        )
        return

    client = Client(account_sid, auth_token)

    message = client.messages.create(
        body=f"Traffic Violation Detected.\nHelmet not worn.\nFine Amount: Rs {fine}",
        from_=from_phone,
        to=phone,
    )

    print("SMS Sent Successfully:", message.sid)
