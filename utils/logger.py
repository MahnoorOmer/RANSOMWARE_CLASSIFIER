# utils/logger.py------------------------version 1 (Initial)

import colorama
from colorama import Fore, Style

# Initialize colorama to work correctly across different terminals and OSes
colorama.init(autoreset=True)

def cprint(text: str, level: str = 'INFO'):
    """Prints a colored and structured message to the terminal."""
    
    if level == 'HEADER':
        # Used for major section headers (e.g., --- 1️⃣ Loading Data ---)
        print(f"\n{Fore.CYAN}{Style.BRIGHT}{text}{Style.RESET_ALL}")
    
    elif level == 'INFO':
        # Standard information messages
        print(f"{Fore.GREEN}{Style.BRIGHT}[INFO] {Style.RESET_ALL}{text}")
        
    elif level == 'SUCCESS':
        # Final success messages
        print(f"{Fore.MAGENTA}{Style.BRIGHT}[SUCCESS] {Style.RESET_ALL}{text}")

    elif level == 'WARN':
        # Warnings like duplicate rows removed
        print(f"{Fore.YELLOW}{Style.BRIGHT}[WARN] {Style.RESET_ALL}{text}")
        
    elif level == 'ERROR':
        # Errors (should be rare)
        print(f"{Fore.RED}{Style.BRIGHT}[ERROR] {Style.RESET_ALL}{text}")
        
    else:
        # Fallback for plain text
        print(text)