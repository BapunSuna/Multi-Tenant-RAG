from colorama import Back, Fore, Style, init

# Initialize Colorama for Windows compatibility and automatic style reset after each print()
init(autoreset=True)

# 1. Foreground text colors
print(Fore.GREEN + "SUCCESS: Process completed without errors.")
print(Fore.YELLOW + "WARNING: Configuration file not found, using defaults.")
print(Fore.RED + "ERROR: Connection refused.")
print(Fore.CYAN + "INFO: Listening on http://127.0.0.1:8000")

# 2. Background colors
print(Back.BLUE + Fore.WHITE + " HIGHLIGHT: White text on a blue background ")

# 3. Text brightness / styles
print(Style.BRIGHT + Fore.MAGENTA + "BRIGHT: High-intensity magenta text")
print(Style.DIM + Fore.WHITE + "DIM: Subtle, low-contrast text")

# 4. Inline mixing (manual reset needed within the same print statement)
print(
    f"Status: {Style.BRIGHT}{Fore.GREEN}ONLINE{Style.RESET_ALL} | "
    f"Mode: {Fore.YELLOW}DEBUG{Style.RESET_ALL}"
)

# Back to normal terminal colors automatically due to autoreset=True
print("Normal unstyled terminal text.")
