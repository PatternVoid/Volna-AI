"""Produce the on-device task inputs using the same templates as Volna for Mac."""
from pathlib import Path
import json,sys,plistlib,hashlib,os,re

source, app = map(Path,sys.argv[1:])
sys.path.insert(0,str(source))
from experiments.stride.corpus import PROSE
from wide.writing import render
from public_cli.tools import cases

prompts=[dict(key='prose_'+lang,lang=lang.upper(),prompt=render("text",PROSE[lang][0],"auto"),tool=False)
         for lang in ('ru','en')]
for t in cases():
    canonical = '\n'.join('|'.join([t['name']]+[f'{k}={row[k]}' for k in sorted(row)])
                          for row in t['inputs'])
    prompts.append(dict(key=t['id'], lang=t['lang'].upper(), prompt=t['prompt'], tool=True,
                        reference=hashlib.sha256(canonical.encode()).hexdigest()))
(app/'prompts.json').write_text(json.dumps(prompts,ensure_ascii=False,indent=2),encoding='utf8')
bundle = os.environ.get("VOLNA_BUNDLE_ID","org.example.volna.simulator")
if not re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+",bundle):
    raise SystemExit("Invalid VOLNA_BUNDLE_ID")
plist=dict(CFBundleIdentifier=bundle,CFBundleExecutable='VolnaBench',
           CFBundleName='VolnaBench',CFBundleDisplayName='Volna Lab',
           CFBundleIcons={'CFBundlePrimaryIcon':{'CFBundleIconFiles':['Icon60']}},
           CFBundlePackageType='APPL',CFBundleVersion='1',CFBundleShortVersionString='0.1',
           LSRequiresIPhoneOS=True, MinimumOSVersion='17.0', UIDeviceFamily=[1],
           CFBundleDevelopmentRegion='ru', CFBundleInfoDictionaryVersion='6.0',
           UISupportedInterfaceOrientations=['UIInterfaceOrientationPortrait'],
           UILaunchScreen={'UIColorName':'Background'}, UIFileSharingEnabled=True,
           LSSupportsOpeningDocumentsInPlace=True,
           UIApplicationSceneManifest={'UIApplicationSupportsMultipleScenes':False})
(app/'Info.plist').write_bytes(plistlib.dumps(plist))
