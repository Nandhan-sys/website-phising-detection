import re
from urllib.parse import urlparse
import numpy as np
import pandas as pd

# List of common brands targeted by phishing
BRAND_LIST = [
    'google', 'apple', 'microsoft', 'paypal', 'netflix', 'amazon', 
    'facebook', 'instagram', 'twitter', 'linkedin', 'yahoo', 'microsoft', 
    'adobe', 'dropbox', 'ebay', 'steam', 'spotify', 'chase', 'wellsfargo', 
    'bofa', 'citi', 'icloud', 'gmail', 'outlook', 'hotmail', 'secureserver'
]

# List of common URL shortening services
SHORTENERS = [
    'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'is.gd', 'buff.ly', 
    'adf.ly', 'ow.ly', 'bit.do', 'mcaf.ee', 'rebrand.ly', 'tiny.cc', 
    'url.ie', 'tiny.one', 'urlz.fr', 'v.gd', 'tr.im', 'shorte.st'
]

# List of suspicious TLDs often associated with phishing
SUSPICIOUS_TLDS = [
    'fit', 'tk', 'gq', 'cf', 'ga', 'xyz', 'top', 'work', 'loan', 
    'click', 'icu', 'gdn', 'bid', 'country', 'stream', 'download', 
    'xin', 'racing', 'win', 'co', 'cc', 'info', 'club', 'online',
    'support', 'security', 'update', 'verify', 'login', 'account'
]

# Words commonly found in phishing URLs
PHISH_HINTS = [
    'login', 'signin', 'secure', 'account', 'update', 'banking', 
    'verify', 'webscr', 'ebayisapi', 'wp', 'admin', 'validation', 
    'confirm', 'free', 'gift', 'bonus', 'pay', 'service', 'billing',
    'signin', 'recovery', 'session', 'ref', 'verification'
]

FEATURE_NAMES = [
    'length_url', 'length_hostname', 'ip', 'nb_dots', 'nb_hyphens', 'nb_at', 'nb_qm', 'nb_and', 'nb_or', 'nb_eq',
    'nb_underscore', 'nb_tilde', 'nb_percent', 'nb_slash', 'nb_star', 'nb_colon', 'nb_comma', 'nb_semicolumn',
    'nb_dollar', 'nb_space', 'nb_www', 'nb_com', 'nb_dslash', 'http_in_path', 'https_token', 'ratio_digits_url',
    'ratio_digits_host', 'punycode', 'port', 'tld_in_path', 'tld_in_subdomain', 'abnormal_subdomain',
    'nb_subdomains', 'prefix_suffix', 'random_domain', 'shortening_service', 'path_extension', 'nb_redirection',
    'nb_external_redirection', 'length_words_raw', 'char_repeat', 'shortest_words_raw', 'shortest_word_host',
    'shortest_word_path', 'longest_words_raw', 'longest_word_host', 'longest_word_path', 'avg_words_raw',
    'avg_word_host', 'avg_word_path', 'phish_hints', 'domain_in_brand', 'brand_in_subdomain', 'brand_in_path',
    'suspecious_tld', 'statistical_report', 'nb_hyperlinks', 'ratio_intHyperlinks', 'ratio_extHyperlinks',
    'ratio_nullHyperlinks', 'nb_extCSS', 'ratio_intRedirection', 'ratio_extRedirection', 'ratio_intErrors',
    'ratio_extErrors', 'login_form', 'external_favicon', 'links_in_tags', 'submit_email', 'ratio_intMedia',
    'ratio_extMedia', 'sfh', 'iframe', 'popup_window', 'safe_anchor', 'onmouseover', 'right_clic', 'empty_title',
    'domain_in_title', 'domain_with_copyright', 'whois_registered_domain', 'domain_registration_length',
    'domain_age', 'web_traffic', 'dns_record', 'google_index', 'page_rank'
]

def extract_lexical_features(url):
    """
    Extracts all lexical (URL string-based) features from the given URL.
    Returns a dictionary of feature name -> value.
    """
    features = {}
    
    # Ensure URL has a protocol, if not add http:// for parsing
    original_url = url
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
        
    try:
        parsed = urlparse(url)
        hostname = parsed.netloc
        path = parsed.path
        query = parsed.query
    except Exception:
        hostname = ""
        path = ""
        query = ""
    
    # Clean hostname (remove port if present)
    hostname_clean = hostname.split(':')[0] if ':' in hostname else hostname
    
    # 1. length_url
    features['length_url'] = len(original_url)
    
    # 2. length_hostname
    features['length_hostname'] = len(hostname_clean)
    
    # 3. ip
    # Check if hostname is IP address (v4 or v6)
    ip_pattern = r'^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$|^([0-9a-fA-F]{1,4}:){7,7}[0-9a-fA-F]{1,4}$'
    features['ip'] = 1 if re.match(ip_pattern, hostname_clean) else 0
    
    # Character counts in the URL
    features['nb_dots'] = original_url.count('.')
    features['nb_hyphens'] = original_url.count('-')
    features['nb_at'] = original_url.count('@')
    features['nb_qm'] = original_url.count('?')
    features['nb_and'] = original_url.count('&')
    
    # nb_or: count '|' or the word 'or' in path/query? We will count '|'
    features['nb_or'] = original_url.count('|')
    
    features['nb_eq'] = original_url.count('=')
    features['nb_underscore'] = original_url.count('_')
    features['nb_tilde'] = original_url.count('~')
    features['nb_percent'] = original_url.count('%')
    features['nb_slash'] = original_url.count('/')
    features['nb_star'] = original_url.count('*')
    features['nb_colon'] = original_url.count(':')
    features['nb_comma'] = original_url.count(',')
    features['nb_semicolumn'] = original_url.count(';')
    features['nb_dollar'] = original_url.count('$')
    
    # nb_space
    features['nb_space'] = original_url.count(' ') + original_url.count('%20')
    
    # nb_www
    features['nb_www'] = original_url.lower().count('www')
    
    # nb_com
    features['nb_com'] = original_url.lower().count('.com') + original_url.lower().count('com')
    
    # nb_dslash: count of '//'
    features['nb_dslash'] = original_url.count('//')
    
    # http_in_path: 1 if 'http' in path
    features['http_in_path'] = 1 if 'http' in path.lower() else 0
    
    # https_token: 1 if 'https' in URL after the protocol
    features['https_token'] = 1 if 'https' in original_url[8:].lower() else 0
    
    # ratio_digits_url
    features['ratio_digits_url'] = sum(c.isdigit() for c in original_url) / len(original_url) if len(original_url) > 0 else 0.0
    
    # ratio_digits_host
    features['ratio_digits_host'] = sum(c.isdigit() for c in hostname_clean) / len(hostname_clean) if len(hostname_clean) > 0 else 0.0
    
    # punycode
    features['punycode'] = 1 if 'xn--' in hostname_clean.lower() else 0
    
    # port
    features['port'] = 1 if parsed.port is not None else 0
    
    # Common TLDs for TLD in path/subdomain checks
    tlds = ['.com', '.org', '.net', '.info', '.biz', '.co', '.us', '.uk', '.ca', '.de', '.fr', '.it', '.ru']
    
    # tld_in_path
    features['tld_in_path'] = 1 if any(tld in path.lower() for tld in tlds) else 0
    
    # tld_in_subdomain
    # Subdomain is everything before the registered domain
    parts = hostname_clean.split('.')
    subdomain_parts = parts[:-2] if len(parts) > 2 else []
    subdomain = ".".join(subdomain_parts)
    features['tld_in_subdomain'] = 1 if any(tld in subdomain.lower() for tld in tlds) else 0
    
    # nb_subdomains
    # e.g., for google.com -> 0 subdomains
    # for mail.google.com -> 1 subdomain
    # for a.b.google.com -> 2 subdomains
    # We can estimate it as max(0, len(parts) - 2)
    features['nb_subdomains'] = max(0, len(parts) - 2)
    
    # abnormal_subdomain
    # 1 if subdomain contains www in a weird place or is too long
    features['abnormal_subdomain'] = 1 if ('www' in subdomain.lower() and not subdomain.lower().startswith('www')) or len(subdomain) > 30 else 0
    
    # prefix_suffix: 1 if '-' is in the domain name
    domain_name = parts[-2] if len(parts) >= 2 else (parts[0] if len(parts) > 0 else "")
    features['prefix_suffix'] = 1 if '-' in domain_name else 0
    
    # random_domain
    # simple check: if domain has high ratio of consonants or is very long and lacks vowels
    vowels = set('aeiou')
    vowel_count = sum(1 for c in domain_name.lower() if c in vowels)
    consonant_count = len(domain_name) - vowel_count
    is_random = 1 if len(domain_name) > 10 and (vowel_count / len(domain_name) < 0.2 or consonant_count > 8) else 0
    features['random_domain'] = is_random
    
    # shortening_service
    features['shortening_service'] = 1 if hostname_clean.lower() in SHORTENERS else 0
    
    # path_extension
    suspicious_exts = ['.exe', '.zip', '.rar', '.pdf', '.docx', '.xlsx', '.scr', '.bat', '.cmd', '.sh', '.dmg']
    features['path_extension'] = 1 if any(path.lower().endswith(ext) for ext in suspicious_exts) else 0
    
    # nb_redirection & nb_external_redirection (we cannot determine statically, set to 0)
    features['nb_redirection'] = 0
    features['nb_external_redirection'] = 0
    
    # Word-based features
    # Split URL by non-alphanumeric characters
    words = [w for w in re.split(r'[^a-zA-Z0-9]', original_url) if w]
    words_host = [w for w in re.split(r'[^a-zA-Z0-9]', hostname_clean) if w]
    words_path = [w for w in re.split(r'[^a-zA-Z0-9]', path) if w]
    
    features['length_words_raw'] = len(words)
    
    # char_repeat
    # Count how many characters are repeated more than 3 times consecutively
    repeats = 0
    for i in range(len(original_url) - 3):
        if original_url[i] == original_url[i+1] == original_url[i+2] == original_url[i+3]:
            repeats += 1
    features['char_repeat'] = repeats
    
    # Word lengths
    features['shortest_words_raw'] = min(len(w) for w in words) if words else 0
    features['shortest_word_host'] = min(len(w) for w in words_host) if words_host else 0
    features['shortest_word_path'] = min(len(w) for w in words_path) if words_path else 0
    
    features['longest_words_raw'] = max(len(w) for w in words) if words else 0
    features['longest_word_host'] = max(len(w) for w in words_host) if words_host else 0
    features['longest_word_path'] = max(len(w) for w in words_path) if words_path else 0
    
    features['avg_words_raw'] = sum(len(w) for w in words) / len(words) if words else 0.0
    features['avg_word_host'] = sum(len(w) for w in words_host) / len(words_host) if words_host else 0.0
    features['avg_word_path'] = sum(len(w) for w in words_path) / len(words_path) if words_path else 0.0
    
    # phish_hints
    features['phish_hints'] = sum(1 for hint in PHISH_HINTS if hint in original_url.lower())
    
    # brand checks
    domain_lower = domain_name.lower()
    features['domain_in_brand'] = 1 if any(brand in domain_lower for brand in BRAND_LIST) else 0
    features['brand_in_subdomain'] = 1 if any(brand in subdomain.lower() for brand in BRAND_LIST) else 0
    features['brand_in_path'] = 1 if any(brand in path.lower() for brand in BRAND_LIST) else 0
    
    # suspicious_tld
    tld = parts[-1] if len(parts) > 0 else ""
    features['suspecious_tld'] = 1 if tld.lower() in SUSPICIOUS_TLDS else 0
    
    # statistical_report
    features['statistical_report'] = 0
    
    return features

def get_default_features():
    """
    Returns average/neutral default values for the HTML and external features.
    These are used when a URL is not found in the dataset.
    """
    defaults = {
        # HTML / Hyperlink features (averages from common web pages)
        'nb_hyperlinks': 15,
        'ratio_intHyperlinks': 0.7,
        'ratio_extHyperlinks': 0.3,
        'ratio_nullHyperlinks': 0.0,
        'nb_extCSS': 1,
        'ratio_intRedirection': 0.0,
        'ratio_extRedirection': 0.0,
        'ratio_intErrors': 0.0,
        'ratio_extErrors': 0.0,
        
        # Form / Element features
        'login_form': 0,
        'external_favicon': 0,
        'links_in_tags': 50.0,  # percentage
        'submit_email': 0,
        'ratio_intMedia': 0.8,
        'ratio_extMedia': 0.2,
        'sfh': 0,
        'iframe': 0,
        'popup_window': 0,
        'safe_anchor': 75.0,  # percentage
        'onmouseover': 0,
        'right_clic': 0,
        
        # Domain / External features
        'empty_title': 0,
        'domain_in_title': 1,
        'domain_with_copyright': 1,
        'whois_registered_domain': 1,
        'domain_registration_length': 365, # 1 year
        'domain_age': 1000, # ~3 years
        'web_traffic': 150000, # moderate Alexa rank
        'dns_record': 1,
        'google_index': 1,
        'page_rank': 3
    }
    return defaults

def get_full_features(url, df_dataset=None):
    """
    Gets the complete 87 features for a URL.
    Checks df_dataset first. If found, returns those exact features.
    If not, extracts lexical features and merges with default HTML/external features.
    
    Returns:
        features_dict: Dict of all 87 features
        found_in_dataset: Boolean indicating if URL was found in dataset
    """
    # 1. Try to find in dataset
    if df_dataset is not None:
        # Standardize URL for lookup (try matching exact, or without trailing slash)
        urls_to_try = [url]
        if url.endswith('/'):
            urls_to_try.append(url[:-1])
        else:
            urls_to_try.append(url + '/')
            
        for u in urls_to_try:
            # Case-insensitive lookup or exact lookup
            match = df_dataset[df_dataset['url'] == u]
            if not match.empty:
                # Found! Convert the row to dictionary
                row = match.iloc[0]
                features_dict = {}
                for col in FEATURE_NAMES:
                    if col in row:
                        features_dict[col] = row[col]
                return features_dict, True
                
    # 2. Not found in dataset, extract and merge
    lexical = extract_lexical_features(url)
    defaults = get_default_features()
    
    # Merge
    full_features = {}
    full_features.update(lexical)
    full_features.update(defaults)
    
    # Ensure all 87 features are present
    for name in FEATURE_NAMES:
        if name not in full_features:
            full_features[name] = 0
            
    return full_features, False

def dict_to_model_input(features_dict):
    """
    Converts a features dictionary to a pandas DataFrame in the correct order and with correct feature names.
    """
    input_vector = [features_dict[name] for name in FEATURE_NAMES]
    return pd.DataFrame([input_vector], columns=FEATURE_NAMES)
