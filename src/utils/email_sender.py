import os
import smtplib
from email.mime.text import MIMEText


def send_email(to_email, subject, body, sender=None, password=None):
    """Send an email via Gmail SMTP. Returns True on success, or an error message string."""
    sender = sender or os.environ.get("EMAIL_USER")
    password = password or os.environ.get("EMAIL_PASS")

    if not sender or not password:
        return "Email credentials not set (EMAIL_USER / EMAIL_PASS)"

    if not to_email:
        return "Recipient email is empty"

    try:
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = sender
        msg['To'] = to_email

        with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(msg)

        return True
    except Exception as e:
        return str(e)
