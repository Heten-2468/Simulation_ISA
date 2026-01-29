"""
ISA LIVE API TEST
Run this to verify Real World Connection.
Requires: Google Maps API Key.
"""

import sys
import json
import requests
import time

print("="*60)
print("  ISA LIVE GOOGLE MAPS CONNECTOR")
print("="*60)

# 1. Get Credentials
api_key = input("Enter your Google Maps API Key: ").strip()

if not api_key:
    print("[ERROR] No API Key provided. Switching to MOCK Mode.")
    print("... [MOCK] Fetching Route: NYC -> Jersey City ...")
    time.sleep(1)
    print("... [MOCK] Traffic: MODERATE ...")
    sys.exit(0)

# 2. Real API Call (Directions)
origin = "Times Square, New York, NY"
dest = "Empire State Building, New York, NY"
url = f"https://maps.googleapis.com/maps/api/directions/json?origin={origin}&destination={dest}&key={api_key}"

print(f"\nRequesting: {origin} -> {dest}...")
try:
    response = requests.get(url)
    data = response.json()
    
    if data['status'] == 'OK':
        route = data['routes'][0]
        leg = route['legs'][0]
        dist = leg['distance']['text']
        dur = leg['duration']['text']
        poly = route['overview_polyline']['points']
        
        print("\n✓ SUCCESS: CONNECTION ESTABLISHED")
        print(f"  > Distance: {dist}")
        print(f"  > Duration: {dur}")
        print(f"  > Polyline (First 50 chars): {poly[:50]}...")
        print("\n[INFO] This data would now be fed into the Simulation Controller.")
        
    else:
        print(f"[ERROR] API Returned: {data['status']}")
        print("Check your API Key / Billing.")

except Exception as e:
    print(f"[CRITICAL] Connection Failed: {e}")
