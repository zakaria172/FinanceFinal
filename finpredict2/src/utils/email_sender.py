
import smtplib
import os
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

logger = logging.getLogger(__name__)

def send_login_notification(to_email: str):
    """
    Sends a login notification email to the user.
    If SMTP credentials are not set in environment variables, 
    logs the event to the console instead (Dummy Mode).
    """
    
    smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", 587))
    smtp_user = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_PASSWORD")

    # Subject and Body
    subject = "Nouveau prédiction de Bourse - Connexion détectée"
    body = f"""
    Bonjour,

    Une nouvelle connexion a été détectée sur votre compte FinPredict ({to_email}).
    
    Si c'était vous, vous pouvez ignorer cet e-mail.
    Si ce n'était pas vous, veuillez changer votre mot de passe immédiatement.

    Cordialement,
    L'équipe FinPredict
    """

    # Check if credentials exist
    if not smtp_user or not smtp_password:
        logger.info("---------------------------------------------------")
        logger.info(f"DUMMY EMAIL MODE: Would send email to {to_email}")
        logger.info(f"Subject: {subject}")
        logger.info("---------------------------------------------------")
        return

    try:
        # Create message
        msg = MIMEMultipart()
        msg['From'] = smtp_user
        msg['To'] = to_email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        # Send email
        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(smtp_user, smtp_password)
        text = msg.as_string()
        server.sendmail(smtp_user, to_email, text)
        server.quit()
        
        logger.info(f"Login notification email sent to {to_email}")

    except Exception as e:
        logger.error(f"Failed to send email to {to_email}: {e}")
