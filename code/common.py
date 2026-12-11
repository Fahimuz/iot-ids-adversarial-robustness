"""Shared configuration for the CICIoT2023 robustness / abstention benchmark."""
import os
import numpy as np

# Paths are set with environment variables so the code runs on any machine.
#   IDS_DATA_DIR : folder holding the CICIoT2023 CSV files (download from the Canadian Institute for Cybersecurity)
#   IDS_OUT_DIR  : where figures/ and tables/ are written (default: ../results)
#   IDS_CACHE    : scratch folder for intermediate arrays and models (default: ../cache)
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("IDS_DATA_DIR", os.path.join(_HERE, "..", "data", "CICIoT2023"))
OUT_DIR = os.environ.get("IDS_OUT_DIR", os.path.join(_HERE, "..", "results"))
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")
CACHE = os.environ.get("IDS_CACHE", os.path.join(_HERE, "..", "cache"))
os.makedirs(CACHE, exist_ok=True)

FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "rst_count",
    "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP",
    "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC",
    "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
]
FI = {f: i for i, f in enumerate(FEATURES)}

FAMILY_OF = {
    "Benign_Final": "Benign",
    "DDoS-ACK_Fragmentation": "DDoS", "DDoS-UDP_Flood": "DDoS", "DDoS-SlowLoris": "DDoS",
    "DDoS-ICMP_Flood": "DDoS", "DDoS-RSTFINFLOOD": "DDoS", "DDoS-PSHACK_FLOOD": "DDoS",
    "DDoS-HTTP_Flood": "DDoS", "DDoS-UDP_Fragmentation": "DDoS", "DDoS-TCP_Flood": "DDoS",
    "DDoS-SYN_Flood": "DDoS", "DDoS-SynonymousIP_Flood": "DDoS", "DDoS-ICMP_Fragmentation": "DDoS",
    "DoS-TCP_Flood": "DoS", "DoS-HTTP_Flood": "DoS", "DoS-SYN_Flood": "DoS", "DoS-UDP_Flood": "DoS",
    "Recon-PingSweep": "Recon", "Recon-OSScan": "Recon", "VulnerabilityScan": "Recon",
    "Recon-PortScan": "Recon", "Recon-HostDiscovery": "Recon",
    "SqlInjection": "Web", "CommandInjection": "Web", "Backdoor_Malware": "Web",
    "Uploading_Attack": "Web", "XSS": "Web", "BrowserHijacking": "Web",
    "DictionaryBruteForce": "BruteForce",
    "MITM-ArpSpoofing": "Spoofing", "DNS_Spoofing": "Spoofing",
    "Mirai-greeth_flood": "Mirai", "Mirai-greip_flood": "Mirai", "Mirai-udpplain": "Mirai",
}
FAMILIES = ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]
FAMILY_LABEL = {"DDoS": "DDoS", "DoS": "DoS", "Mirai": "Mirai", "Recon": "Reconnaissance",
                "Spoofing": "Spoofing", "Web": "Web-based", "BruteForce": "Brute force", "Benign": "Benign"}
CLASSES = sorted(FAMILY_OF)            # 34 folder-level classes
SEEDS = [0, 1, 2, 3, 4]
BENIGN_CAP, ATTACK_CAP = 400_000, 30_000
N_BLOCKS = 10                          # contiguous temporal blocks per capture file
FILE_GROUP_MIN = 10                    # classes with >= this many capture files are grouped by file
FPR_PRIMARY, FPR_SENS = 0.01, 0.05
EPSILONS = [0.01, 0.03, 0.05, 0.10]
K_BUDGETS = [1, 2, 4, 8]
COVERAGES = [0.80, 0.90, 0.95]
SIZE_CEIL_MB, LAT_CEIL_MS = 2.0, 2.0
