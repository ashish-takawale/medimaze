import os
import time
import shutil
import requests
import logging
import socket
import threading
import json
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pynetdicom import AE, evt, AllStoragePresentationContexts, debug_logger
from pynetdicom.sop_class import (
    DigitalXRayImageStorageForPresentation,
    ComputedRadiographyImageStorage,
    Verification
)
from pydicom import dcmread, dcmwrite
from pydicom.uid import ImplicitVRLittleEndian, ExplicitVRLittleEndian, generate_uid
from router_utils.generate_hl7 import generate_hl7_report

# Configure logging with detailed format
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s:%(message)s')
logger = logging.getLogger('router')
debug_logger()

# Configuration constants
EMAIL = "krs"
PASSWORD = "krs@123"
UPLOAD_DIR = "./Uploads"
ARCHIVE_DIR = "./archive"
LOGIN_URL = "http://10.65.52.45/api/v1/login"
UPLOAD_URL = "http://10.65.52.45/api/v1/upload"
EXPECTED_AE_TITLE = "CXRAI"
HL7_SERVER_IP = '10.65.52.90'
HL7_SERVER_PORT = 6661
PAYLOAD_DIR = '/home/administrator/xray_krsnaa/data/payloads'
PACS_SERVER_IP = '10.65.52.60'
PACS_SERVER_PORT = 104
PACS_AE_TITLE = 'MEDSYNAPSE'
TOKEN_REFRESH_INTERVAL = 3600  # 1 hour

# Ensure directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(ARCHIVE_DIR, exist_ok=True)

class DICOMRouter:
    def __init__(self):
        self._token = None
        self.unique_id = None
        self.last_dataset = None
        self.hl7_sent = False
        self.token_lock = threading.Lock()
        self.initialize_token()
        self.start_token_refresh()

    def check_server_health(self, url="http://10.65.52.45/health"):
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                logger.debug(f"Server health check passed for {url}")
                return True
            logger.warning(f"Server health check failed for {url}: status={response.status_code}")
        except requests.exceptions.RequestException as e:
            logger.warning(f"Server health check failed for {url}: {e}")
        return False

    def save_token(self, token):
        try:
            with open("token_cache.json", "w") as f:
                json.dump({"token": token, "timestamp": time.time()}, f)
            logger.debug("Token cached to disk")
        except Exception as e:
            logger.error(f"Failed to cache token: {e}")

    def load_cached_token(self):
        try:
            with open("token_cache.json", "r") as f:
                data = json.load(f)
            if time.time() - data["timestamp"] < 3600:
                logger.debug("Loaded valid cached token")
                return data["token"]
            logger.debug("Cached token expired")
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            logger.debug("No valid cached token found")
        return None

    def initialize_token(self):
        logger.debug("Attempting to initialize token")
        max_attempts = 5
        attempt = 1
        while attempt <= max_attempts:
            token = self.login_and_get_token(EMAIL, PASSWORD)
            if token:
                with self.token_lock:
                    self._token = token
                logger.debug("Token initialization successful")
                return
            logger.error(f"Failed to get token (attempt {attempt}/{max_attempts}), retrying in 30 seconds...")
            time.sleep(30)
            attempt += 1
        token = self.load_cached_token()
        if token:
            with self.token_lock:
                self._token = token
            logger.warning("Using cached token due to repeated login failures")
            return
        logger.critical("Max token initialization attempts reached. Exiting...")
        raise RuntimeError("Failed to initialize token after maximum attempts")

    def get_token(self):
        with self.token_lock:
            return self._token

    def start_token_refresh(self):
        def refresh():
            logger.debug("Starting token refresh")
            try:
                self.initialize_token()
                logger.info("Token refreshed successfully")
            except Exception as e:
                logger.error(f"Token refresh failed: {e}")
            threading.Timer(TOKEN_REFRESH_INTERVAL, refresh).start()
        threading.Timer(TOKEN_REFRESH_INTERVAL, refresh).start()
        logger.info("Token refresh scheduled every 1 hour.")

    def login_and_get_token(self, email, password):
        if not self.check_server_health():
            logger.warning("Login server unavailable, attempting to use cached token")
            return self.load_cached_token()

        cached_token = self.load_cached_token()
        if cached_token:
            return cached_token

        logger.debug(f"Logging in to {LOGIN_URL} with email: {email}")
        session = requests.Session()
        retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        session.mount('http://', HTTPAdapter(max_retries=retries))

        try:
            response = session.post(
                LOGIN_URL,
                json={"email": email, "password": password},
                timeout=180
            )
            logger.debug(f"Login response: status={response.status_code}, body={response.text}")
            if response.status_code == 200:
                token = response.json().get("idToken")
                if token:
                    logger.info("Token retrieved successfully")
                    self.save_token(token)
                    return token
                logger.error("Login successful, but token missing in response")
            else:
                logger.error(f"Login failed: {response.status_code} - {response.text}")
        except requests.exceptions.RequestException as e:
            logger.exception(f"Exception during login: {e}")
        return None

    def check_upload_server_health(self):
        return self.check_server_health("http://10.65.52.45/health")

    def store_dicom(self, ds, directory):
        logger.debug("Entering store_dicom")
        patient_id = getattr(ds, 'PatientID', 'Unknown')
        patient_name = str(getattr(ds, 'PatientName', 'Unknown')).replace('^', '_')
        sop_instance_uid = getattr(ds, 'SOPInstanceUID', 'Unknown')
        logger.debug(f"Storing DICOM: PatientID={patient_id}, PatientName={patient_name}, SOPInstanceUID={sop_instance_uid}")
        patient_dir = os.path.join(directory, f"{patient_name}_{patient_id}")
        os.makedirs(patient_dir, exist_ok=True)
        filepath = os.path.join(patient_dir, f"{sop_instance_uid}.dcm")
        ds.save_as(filepath, write_like_original=False)
        if os.path.exists(filepath):
            logger.info(f"Stored DICOM file at {filepath}")
        else:
            logger.error(f"Failed to store DICOM file at {filepath}")
        return patient_dir, filepath

    def validate_uid(self, uid, max_length=64):
        if len(str(uid)) > max_length:
            logger.warning(f"UID too long: {uid}, truncating to {max_length} characters")
            return str(uid)[:max_length]
        return str(uid)

    def fix_and_send_dicom(self, original_dicom_path, patient_dir):
        logger.debug(f"Entering fix_and_send_dicom: original_dicom_path={original_dicom_path}, patient_dir={patient_dir}")
        if not self.unique_id:
            logger.error("No unique_id set. Skipping DICOM processing.")
            return
        try:
            original_dicom_path = os.path.abspath(original_dicom_path)
            payload_dicom_path = os.path.abspath(os.path.join(PAYLOAD_DIR, self.unique_id, 'dicom.dcm'))

            retries = 10
            delay = 3
            for attempt in range(retries):
                logger.debug(f"Checking for payload DICOM (attempt {attempt + 1}): {payload_dicom_path}")
                if os.path.exists(payload_dicom_path):
                    break
                time.sleep(delay)
            else:
                logger.warning(f"Payload DICOM not found after {retries} attempts: {payload_dicom_path}. Using original instead.")
                payload_dicom_path = original_dicom_path

            if not os.path.exists(payload_dicom_path):
                logger.error(f"DICOM file not found: {payload_dicom_path}. Skipping processing.")
                return

            ds = dcmread(payload_dicom_path)
            logger.debug(f"Read DICOM: SOPInstanceUID={ds.SOPInstanceUID}")

            current_transfer_syntax = ds.file_meta.TransferSyntaxUID
            target_transfer_syntax = ImplicitVRLittleEndian
            if current_transfer_syntax != target_transfer_syntax:
                logger.info(f"Converting transfer syntax from {current_transfer_syntax} to {target_transfer_syntax}")
                try:
                    ds = ds.decompress()
                    ds.file_meta.TransferSyntaxUID = target_transfer_syntax
                except Exception as e:
                    logger.error(f"Failed to convert transfer syntax: {e}")
                    return

            ds.SOPInstanceUID = self.validate_uid(generate_uid(prefix="1.2.156.112677.1000."))
            ds.SeriesInstanceUID = self.validate_uid(generate_uid(prefix="1.2.156.112677.1000."))
            if (0x0018, 0x1152) in ds:
                ds[(0x0018, 0x1152)].value = '2'
            if (0x0008, 0x0050) in ds and len(str(ds[(0x0008, 0x0050)].value)) > 16:
                ds[(0x0008, 0x0050)].value = str(ds[(0x0008, 0x0050)].value)[:16]
            if (0x0400, 0x0561) in ds:
                for item in ds[(0x0400, 0x0561)]:
                    if (0x0400, 0x0550) in item:
                        for sub_item in item[(0x0400, 0x0550)]:
                            if (0x0008, 0x0018) in sub_item and sub_item[(0x0008, 0x0018)].value == '1.2.840.010882.1123456.61722484670239.7299496443398145':
                                sub_item[(0x0008, 0x0018)].value = self.validate_uid(generate_uid(prefix="1.2.156.112677.1000."))
            if (0x0018, 0x1153) in ds and isinstance(ds[(0x0018, 0x1153)].value, float):
                ds[(0x0018, 0x1153)].value = int(ds[(0x0018, 0x1153)].value)

            if 'SeriesDescription' in ds:
                logger.info(f"Original SeriesDescription: {ds.SeriesDescription}")
                ds.SeriesDescription = "AI Processed Image"
            else:
                ds.add_new((0x0008, 0x103E), 'LO', "AI Processed Image")
                logger.info("SeriesDescription not present. Added new 'AI Processed Image'.")

            logger.info(f"Set SeriesDescription to: {ds.SeriesDescription}")

            payload_fixed_path = os.path.join(PAYLOAD_DIR, self.unique_id, 'fixed_dicom.dcm')
            dcmwrite(payload_fixed_path, ds, write_like_original=False)
            logger.info(f"Saved fixed DICOM in PAYLOAD_DIR: {payload_fixed_path}")

            fixed_dicom_path = os.path.join(patient_dir, f"{ds.SOPInstanceUID}_fixed.dcm")
            dcmwrite(fixed_dicom_path, ds, write_like_original=False)
            logger.info(f"Stored fixed DICOM alongside original: {fixed_dicom_path}")

            ae = AE(ae_title="CXRAI")
            syntaxes = [ImplicitVRLittleEndian, ExplicitVRLittleEndian]
            classes = [DigitalXRayImageStorageForPresentation, ComputedRadiographyImageStorage]
            for sop in classes:
                ae.add_requested_context(sop, syntaxes)
            logger.debug(f"Attempting to associate with PACS: {PACS_SERVER_IP}:{PACS_SERVER_PORT}, AE Title: {PACS_AE_TITLE}")
            assoc = ae.associate(PACS_SERVER_IP, PACS_SERVER_PORT, ae_title=PACS_AE_TITLE)
            if assoc.is_established:
                logger.info(f"Final DICOM file path being sent to PACS: {fixed_dicom_path}")
                status = assoc.send_c_store(ds)
                if getattr(status, 'Status', None) == 0x0000:
                    logger.info(f"Success: DICOM file sent (SOP Instance UID: {ds.SOPInstanceUID})")
                else:
                    logger.error(f"Failed: C-STORE status {hex(getattr(status, 'Status', None))}")
                assoc.release()
            else:
                logger.error("Failed to establish association with PACS server")
        except Exception as e:
            logger.exception(f"Error fixing and sending DICOM: {e}")
        logger.debug("Exiting fix_and_send_dicom")

    def get_hl7_report(self, uid):
        logger.debug(f"Entering get_hl7_report: uid={uid}")
        xray_file = os.path.join(PAYLOAD_DIR, uid, 'dicom.dcm')
        prediction2_json_path = os.path.abspath(os.path.join(PAYLOAD_DIR, uid, 'pred2.json'))
        retries = 20
        delay = 3
        for attempt in range(retries):
            logger.debug(f"Checking for pred2.json (attempt {attempt + 1}): {prediction2_json_path}")
            if os.path.exists(prediction2_json_path):
                try:
                    generate_hl7_report(xray_file, prediction2_json_path, os.path.join(PAYLOAD_DIR, uid))
                    report_path = os.path.join(PAYLOAD_DIR, uid, 'report.hl7')
                    logger.debug(f"HL7 report generated: {report_path}")
                    return report_path
                except Exception as e:
                    logger.error(f"Error generating HL7 report with pred2.json: {e}")
                    break
            time.sleep(delay)
        logger.warning(f"pred2.json not found after {retries} attempts, generating minimal HL7 report")
        try:
            generate_hl7_report(xray_file, None, os.path.join(PAYLOAD_DIR, uid))
            report_path = os.path.join(PAYLOAD_DIR, uid, 'report.hl7')
            logger.debug(f"HL7 report generated (fallback): {report_path}")
            return report_path
        except Exception as e:
            logger.error(f"Failed to generate fallback HL7 report: {e}")
            return None

    def send_hl7_report(self):
        logger.debug("Entering send_hl7_report")
        if not self.unique_id:
            logger.error("No unique_id set. Skipping HL7 report send.")
            return False
        try:
            HL7_MESSAGE_PATH = self.get_hl7_report(self.unique_id)
            if not HL7_MESSAGE_PATH:
                logger.error("No HL7 report generated, skipping send")
                return False
            logger.debug(f"Checking for HL7 file: {HL7_MESSAGE_PATH}")
            retries = 10
            delay = 2
            for attempt in range(retries):
                if os.path.exists(HL7_MESSAGE_PATH):
                    with open(HL7_MESSAGE_PATH, 'r') as file:
                        hl7_data = file.read()
                    break
                logger.debug(f"HL7 file not found (attempt {attempt + 1}), retrying in {delay}s")
                time.sleep(delay)
            else:
                raise FileNotFoundError(f"HL7 file not found at {HL7_MESSAGE_PATH} after {retries} attempts")
            mllp_message = b'\x0b' + hl7_data.encode() + b'\x1c\x0d'
            logger.debug(f"Connecting to HL7 server: {HL7_SERVER_IP}:{HL7_SERVER_PORT}")
            with socket.create_connection((HL7_SERVER_IP, HL7_SERVER_PORT), timeout=30) as sock:
                sock.sendall(mllp_message)
                logger.info("HL7 message sent, waiting for ACK...")
                response = sock.recv(4096)
                ack_message = response.decode(errors='ignore')
                logger.info(f"Received HL7 ACK: {ack_message}")
                if "MSA|AA" not in ack_message:
                    raise ValueError(f"Invalid ACK received: {ack_message}")
                self.hl7_sent = True
                logger.debug("HL7 report sent successfully")
                return True
        except Exception as e:
            logger.exception("Failed to send HL7 message over MLLP")
            return False
        finally:
            logger.debug("Exiting send_hl7_report")

    def handle_store(self, event):
        logger.debug("Entering handle_store")
        self.unique_id = None
        self.hl7_sent = False

        if not self.check_upload_server_health():
            logger.error("Upload server is unavailable. Skipping DICOM processing.")
            return 0x0000

        ds = event.dataset
        ds.file_meta = event.file_meta
        logger.debug(f"Received dataset: SOPInstanceUID={getattr(ds, 'SOPInstanceUID', 'Unknown')}, "
                     f"PatientID={getattr(ds, 'PatientID', 'Unknown')}, "
                     f"FileMeta={ds.file_meta}")
        patient_dir, filepath = self.store_dicom(ds, UPLOAD_DIR)
        self.last_dataset = ds

        logger.info(f"Posting original file {filepath}")
        try:
            with open(filepath, 'rb') as f:
                upload_file = {'file': (os.path.basename(filepath), f)}
                headers = {"Authorization": f"Bearer {self.get_token()}"}
                session = requests.Session()
                retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
                session.mount('http://', HTTPAdapter(max_retries=retries))

                for attempt in range(3):
                    try:
                        logger.debug(f"Posting to {UPLOAD_URL} (attempt {attempt + 1})")
                        response = session.post(
                            UPLOAD_URL,
                            files=upload_file,
                            data={'post_results': True},
                            headers=headers,
                            verify=False,
                            timeout=30
                        )
                        logger.info(f"Upload response: status={response.status_code}, body={response.text}")
                        if response.status_code == 200:
                            json_response = response.json()
                            self.unique_id = json_response.get("unique_id")
                            if not self.unique_id or self.unique_id == "N/A":
                                logger.error(f"Invalid unique_id received: {self.unique_id}")
                                return 0x0000
                            logger.info(f"Unique ID: {self.unique_id}")
                            self.send_hl7_report()
                            self.fix_and_send_dicom(filepath, patient_dir)
                            break
                        else:
                            logger.warning(f"Upload failed: status={response.status_code}, body={response.text}")
                            if attempt < 2:
                                time.sleep(5 * (2 ** attempt))
                            else:
                                logger.error("All upload attempts failed. Skipping DICOM processing.")
                                return 0x0000
                    except requests.exceptions.RequestException as e:
                        logger.warning(f"Upload attempt {attempt + 1} failed for {filepath}: {e}")
                        if attempt < 2:
                            time.sleep(5 * (2 ** attempt))
                        else:
                            logger.error("All upload attempts failed due to request exception.")
                            return 0x0000
        except Exception as e:
            logger.exception(f"Could not open file {filepath}: {e}")
            return 0x0000
        logger.debug("Exiting handle_store")
        return 0x0000

    def handle_release(self, event):
        logger.debug("Entering handle_release")
        logger.info("DICOM association released")
        if not self.hl7_sent and self.unique_id:
            logger.debug("Attempting to send HL7 report on release")
            self.send_hl7_report()
        else:
            logger.debug("Skipping HL7 report send: hl7_sent=%s, unique_id=%s", self.hl7_sent, self.unique_id)
        self.cleanup()
        logger.debug("Exiting handle_release")

    def handle_request(self, event):
        logger.debug("Entering handle_request")
        calling_ae_title = event.assoc.requestor.primitive.calling_ae_title.strip()
        called_ae_title = event.assoc.requestor.primitive.called_ae_title.strip()
        logger.debug(f"Presentation contexts: {event.assoc.requestor.primitive.presentation_context_definition_list}")
        logger.info(f"Association request from {calling_ae_title} to {called_ae_title}")
        if called_ae_title != EXPECTED_AE_TITLE:
            logger.warning("Association rejected due to AE Title mismatch")
            logger.debug("Exiting handle_request: AE title mismatch")
            return 0x03
        logger.debug("Exiting handle_request: Accepted")
        return 0x00

    def handle_echo(self, event):
        logger.debug("Entering handle_echo")
        calling_ae_title = event.assoc.requestor.primitive.calling_ae_title.strip()
        called_ae_title = event.assoc.requestor.primitive.called_ae_title.strip()
        logger.info(f"C-ECHO request from {calling_ae_title} to {called_ae_title}")
        if called_ae_title != EXPECTED_AE_TITLE:
            logger.warning("C-ECHO rejected due to AE Title mismatch")
            logger.debug("Exiting handle_echo: AE title mismatch")
            return 0x03
        logger.debug("Exiting handle_echo: Accepted")
        return 0x00

    def cleanup(self):
        logger.debug("Entering cleanup")
        try:
            if hasattr(self, 'last_dataset') and self.last_dataset:
                patient_id = getattr(self.last_dataset, 'PatientID', 'Unknown')
                patient_name = str(getattr(self.last_dataset, 'PatientName', 'Unknown')).replace('^', '_')
                patient_dir = os.path.join(UPLOAD_DIR, f"{patient_name}_{patient_id}")
                logger.debug(f"Checking patient directory: {patient_dir}")
                if os.path.exists(patient_dir):
                    archive_path = os.path.join(ARCHIVE_DIR, os.path.basename(patient_dir))
                    shutil.move(patient_dir, archive_path)
                    logger.info(f"Archived DICOM files to {archive_path}")
                else:
                    logger.debug(f"Patient directory not found: {patient_dir}")
        except Exception as e:
            logger.exception(f"Error during cleanup: {e}")
        finally:
            self.unique_id = None
            self.last_dataset = None
            self.hl7_sent = False
            logger.debug("Exiting cleanup")

def run_server():
    logger.debug("Entering run_server")
    while True:
        try:
            dicom_router = DICOMRouter()
            handlers = [
                (evt.EVT_C_STORE, dicom_router.handle_store),
                (evt.EVT_RELEASED, dicom_router.handle_release),
                (evt.EVT_REQUESTED, dicom_router.handle_request),
                (evt.EVT_C_ECHO, dicom_router.handle_echo)
            ]
            ae = AE(ae_title=EXPECTED_AE_TITLE)
            ae.add_supported_context(Verification, [ImplicitVRLittleEndian, ExplicitVRLittleEndian])
            transfer_syntaxes = [ImplicitVRLittleEndian, ExplicitVRLittleEndian]
            for context in AllStoragePresentationContexts:
                ae.add_supported_context(context.abstract_syntax, transfer_syntaxes)
            ae.acse_timeout = 60
            ae.dimse_timeout = 120
            ae.network_timeout = 120
            logger.info("Starting DICOM server on 0.0.0.0:4242...")
            logger.debug("Supported contexts configured")
            ae.start_server(
                ('0.0.0.0', 4242),
                block=True,
                evt_handlers=handlers,
                ae_title=EXPECTED_AE_TITLE
            )
        except Exception as e:
            logger.exception(f"Server error: {e}")
            logger.info("Restarting server in 30 seconds...")
            time.sleep(30)
        finally:
            if 'ae' in locals():
                try:
                    ae.shutdown()
                    logger.debug("DICOM server shutdown")
                except:
                    pass
            logger.debug("Exiting run_server loop iteration")

if __name__ == "__main__":
    print('\n\n running debugged image router with token refresh!\n\n')
    run_server()