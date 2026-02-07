import xml.etree.ElementTree as ET
import csv
import os
from glob import glob

# Configuration
xml_file = '16657_91839_2025-06-09_03-03-53_current/final1.xml'  # Change this to your XML file
ns = {'txc': 'http://www.transxchange.org.uk/'}

# Parse XML
tree = ET.parse(xml_file)
root = tree.getroot()

# ==================== EXTRACT STOP POINTS ====================
print("Extracting stop points...")
stops = []
for stop in root.findall('.//txc:AnnotatedStopPointRef', ns):
    row = {
        'StopPointRef': stop.findtext('txc:StopPointRef', default='', namespaces=ns),
        'CommonName': stop.findtext('txc:CommonName', default='', namespaces=ns),
        'Longitude': '',
        'Latitude': ''
    }
    location = stop.find('txc:Location', ns)
    if location is not None:
        row['Longitude'] = location.findtext('txc:Longitude', default='', namespaces=ns)
        row['Latitude'] = location.findtext('txc:Latitude', default='', namespaces=ns)
    stops.append(row)

if stops:
    with open('stops.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=stops[0].keys())
        writer.writeheader()
        writer.writerows(stops)
    print(f"✅ Saved {len(stops)} stops to 'stops.csv'")

# ==================== EXTRACT VEHICLE JOURNEYS ====================
print("Extracting vehicle journeys...")
journeys = []
for journey in root.findall('.//txc:VehicleJourney', ns):
    row = {
        'OperatorRef': journey.findtext('txc:OperatorRef', default='', namespaces=ns),
        'VehicleJourneyCode': journey.findtext('txc:VehicleJourneyCode', default='', namespaces=ns),
        'ServiceRef': journey.findtext('txc:ServiceRef', default='', namespaces=ns),
        'LineRef': journey.findtext('txc:LineRef', default='', namespaces=ns),
        'JourneyPatternRef': journey.findtext('txc:JourneyPatternRef', default='', namespaces=ns),
        'DepartureTime': journey.findtext('txc:DepartureTime', default='', namespaces=ns),
    }
    journeys.append(row)

if journeys:
    with open('vehicle_journeys.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=journeys[0].keys())
        writer.writeheader()
        writer.writerows(journeys)
    print(f"✅ Saved {len(journeys)} vehicle journeys to 'vehicle_journeys.csv'")

# ==================== EXTRACT OPERATORS ====================
print("Extracting operators...")
operators = []
for operator in root.findall('.//txc:Operator', ns):
    row = {
        'OperatorID': operator.get('id', ''),
        'NationalOperatorCode': operator.findtext('txc:NationalOperatorCode', default='', namespaces=ns),
        'OperatorCode': operator.findtext('txc:OperatorCode', default='', namespaces=ns),
        'OperatorShortName': operator.findtext('txc:OperatorShortName', default='', namespaces=ns),
        'LicenceNumber': operator.findtext('txc:LicenceNumber', default='', namespaces=ns),
    }
    operators.append(row)

if operators:
    with open('operators.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=operators[0].keys())
        writer.writeheader()
        writer.writerows(operators)
    print(f"✅ Saved {len(operators)} operators to 'operators.csv'")

# ==================== EXTRACT SERVICES ====================
print("Extracting services...")
services = []
for service in root.findall('.//txc:Service', ns):
    row = {
        'ServiceCode': service.findtext('txc:ServiceCode', default='', namespaces=ns),
        'RegisteredOperatorRef': service.findtext('txc:RegisteredOperatorRef', default='', namespaces=ns),
        'PublicUse': service.findtext('txc:PublicUse', default='', namespaces=ns),
    }
    services.append(row)

if services:
    with open('services.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=services[0].keys())
        writer.writeheader()
        writer.writerows(services)
    print(f"✅ Saved {len(services)} services to 'services.csv'")

print("\n✅ All data extracted successfully!")