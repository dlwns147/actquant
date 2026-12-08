"""12-01 FROZEN lexicon for the semantic rule-induction generator (Codex R3 B1 + Claude change (i)). 20 disjoint everyday categories x 30
unambiguous single words; written by hand, no benchmark data, no benchmark ontology (not question types / intents / domains). The file hash is
recorded in every output row; any edit makes a new generator."""
LEXICON = {
    'mammal': 'dog cat horse cow sheep goat pig rabbit mouse rat lion tiger bear wolf fox deer elephant giraffe zebra monkey gorilla kangaroo koala camel donkey squirrel hedgehog otter beaver badger',
    'bird': 'sparrow eagle hawk owl parrot pigeon crow robin swan duck goose penguin ostrich flamingo pelican seagull falcon peacock heron stork woodpecker canary vulture hummingbird magpie raven finch cuckoo albatross toucan',
    'fish': 'salmon trout tuna cod herring sardine mackerel carp catfish bream perch halibut anchovy haddock tilapia whiting eel shark marlin swordfish piranha goldfish minnow sturgeon mullet snapper grouper flounder barracuda guppy',
    'fruit': 'apple banana orange grape mango pear peach plum cherry lemon lime kiwi papaya pineapple apricot fig quince coconut melon watermelon strawberry raspberry blueberry blackberry pomegranate guava lychee nectarine tangerine grapefruit',
    'vegetable': 'carrot potato onion garlic cabbage lettuce spinach broccoli cauliflower celery cucumber pumpkin zucchini radish turnip beetroot asparagus artichoke leek kale eggplant okra parsnip yam pea bean corn chard endive shallot',
    'instrument': 'piano violin guitar cello flute trumpet drum harp clarinet saxophone trombone oboe bassoon banjo mandolin accordion harmonica tuba ukulele xylophone marimba harpsichord bagpipe sitar lute tambourine cymbal viola piccolo bugle',
    'tool': 'hammer screwdriver wrench saw drill chisel pliers spanner axe shovel rake hoe crowbar mallet wheelbarrow sander trowel clamp vise awl hatchet pickaxe sledgehammer scythe sickle machete pitchfork stapler tweezers scraper',
    'vehicle': 'car bus truck bicycle motorcycle train tram van taxi tractor scooter ambulance limousine jeep minivan trolley wagon carriage sled snowmobile forklift bulldozer moped minibus caravan lorry rickshaw unicycle tricycle hearse',
    'clothing': 'shirt trousers jacket coat dress skirt sweater blouse jeans shorts scarf glove sock boot sandal hat cap vest hoodie tie belt pajamas overalls cardigan raincoat poncho kimono sarong apron tuxedo',
    'furniture': 'chair table sofa bed desk wardrobe bookcase dresser stool bench armchair cabinet couch ottoman cupboard sideboard nightstand recliner futon hammock crib bunk headboard footstool chaise credenza hutch loveseat divan cot',
    'body_part': 'arm leg hand foot head neck shoulder elbow wrist knee ankle finger thumb toe chest stomach back hip thigh collarbone shin heel knuckle chin cheek forehead eyebrow eyelid nostril jaw',
    'kitchenware': 'spoon fork knife plate bowl cup mug kettle saucepan cleaver ladle spatula whisk colander grater sieve teapot jug tray skillet wok tongs peeler corkscrew casserole oven toaster blender skewer funnel',
    'sport': 'football tennis basketball baseball curling rugby golf hockey volleyball badminton swimming boxing wrestling fencing archery rowing sailing surfing skiing skating cycling karate judo snooker polo lacrosse softball handball bowling diving',
    'country': 'France Germany Italy Spain Portugal Norway Sweden Finland Poland Greece Belgium Egypt Kenya Nigeria Brazil Argentina Chile Peru Mexico Canada Japan China India Thailand Vietnam Indonesia Australia Ireland Austria Hungary',
    'element': 'hydrogen helium lithium carbon nitrogen oxygen fluorine neon sodium magnesium aluminium silicon phosphorus sulfur chlorine argon potassium calcium iron copper zinc silver gold platinum bismuth tungsten uranium nickel cobalt titanium',
    'tree': 'oak pine maple birch willow cedar elm acacia beech spruce fir poplar sycamore chestnut walnut cypress redwood sequoia magnolia hawthorn alder aspen hemlock juniper larch linden mahogany teak eucalyptus baobab',
    'insect': 'ant bee wasp beetle butterfly moth housefly mosquito grasshopper cricket cockroach dragonfly ladybird termite flea louse aphid firefly hornet locust mantis earwig cicada gnat weevil silverfish midge damselfly katydid bumblebee',
    'profession': 'doctor nurse teacher lawyer engineer farmer baker butcher carpenter plumber electrician pilot sailor soldier firefighter policeman dentist pharmacist architect accountant journalist librarian chef waiter cashier mechanic tailor barber surgeon veterinarian',
    'beverage': 'coffee tea milk juice water wine beer whisky vodka rum gin brandy cider lemonade cocoa soda champagne sake tequila espresso latte cappuccino smoothie milkshake kombucha sherry cognac vermouth absinthe mead',
    'building': 'house castle church temple mosque cathedral palace hospital school library museum factory warehouse barn cottage skyscraper tower lighthouse stadium theatre cinema prison chapel hotel airport station monastery bungalow mansion pagoda',
}
CATS = {k: v.split() for k, v in LEXICON.items()}
assert len(CATS) == 20 and all(len(v) == 30 for v in CATS.values()), {k: len(v) for k, v in CATS.items()}
_all = [w.lower() for v in CATS.values() for w in v]
assert len(_all) == len(set(_all)), sorted({w for w in _all if _all.count(w) > 1})
