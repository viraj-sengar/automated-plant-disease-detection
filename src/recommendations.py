"""Actionable disease recommendations covering all 38 PlantVillage classes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiseaseRecommendation:
    crop: str
    condition: str
    is_healthy: bool
    severity: str
    summary: str
    suggested_action: str
    prevention: str


# Mapping covers all 38 standard PlantVillage categories.
RECOMMENDATIONS: dict[str, DiseaseRecommendation] = {
    "Apple___Apple_scab": DiseaseRecommendation(
        crop="Apple",
        condition="Apple Scab",
        is_healthy=False,
        severity="Moderate to High",
        summary="Fungal infection (Venturia inaequalis) causing olive-green to dark scabby lesions on leaves and fruit.",
        suggested_action="Apply protective fungicides such as captan, mancozeb, or myclobutanil and remove fallen infected leaves.",
        prevention="Prune canopy for airflow, clear leaf litter in autumn, and plant scab-resistant cultivars.",
    ),
    "Apple___Black_rot": DiseaseRecommendation(
        crop="Apple",
        condition="Black Rot",
        is_healthy=False,
        severity="High",
        summary="Fungal disease (Botryosphaeria obtusa) producing frog-eye leaf spots, fruit rot, and limb cankers.",
        suggested_action="Prune out dead wood and mummified fruit; apply captan or thiophanate-methyl fungicide per label.",
        prevention="Sanitize pruning tools, remove nearby wild/dead host branches, and maintain balanced tree nutrition.",
    ),
    "Apple___Cedar_apple_rust": DiseaseRecommendation(
        crop="Apple",
        condition="Cedar Apple Rust",
        is_healthy=False,
        severity="Moderate",
        summary="Fungal rust (Gymnosporangium juniperi-virginianae) forming bright yellow-orange spots on upper leaf surfaces.",
        suggested_action="Apply myclobutanil or mancozeb fungicide starting at pink-bud stage through early petal fall.",
        prevention="Remove nearby juniper/red cedar galls if feasible and choose rust-resistant apple varieties.",
    ),
    "Apple___healthy": DiseaseRecommendation(
        crop="Apple",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Leaf tissue appears vibrant green with no visible fungal spots, rust pustules, or necrotic lesions.",
        suggested_action="No chemical treatment needed. Continue routine scouting and balanced irrigation.",
        prevention="Maintain proper pruning, mulching, and seasonal preventative sanitation.",
    ),
    "Blueberry___healthy": DiseaseRecommendation(
        crop="Blueberry",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Foliage looks healthy with uniform coloration and intact leaf margins.",
        suggested_action="No intervention required. Keep soil pH between 4.5 and 5.5 and monitor moisture.",
        prevention="Apply organic pine-bark mulch and inspect weekly for early pest or fungal signs.",
    ),
    "Cherry_(including_sour)___Powdery_mildew": DiseaseRecommendation(
        crop="Cherry",
        condition="Powdery Mildew",
        is_healthy=False,
        severity="Moderate",
        summary="Fungal growth (Podosphaera clandestina) creating white powdery patches and curled young leaves.",
        suggested_action="Apply wettable sulfur, potassium bicarbonate, or trifloxystrobin fungicide on affected foliage.",
        prevention="Avoid excess nitrogen fertilization, prune dense shoots, and water at the root zone.",
    ),
    "Cherry_(including_sour)___healthy": DiseaseRecommendation(
        crop="Cherry",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Leaves are clean and free from powdery mildew or shot-hole lesions.",
        suggested_action="No treatment required. Continue regular orchard monitoring.",
        prevention="Ensure good air circulation and avoid overhead irrigation late in the day.",
    ),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": DiseaseRecommendation(
        crop="Corn (Maize)",
        condition="Gray Leaf Spot",
        is_healthy=False,
        severity="Moderate to High",
        summary="Fungal disease (Cercospora zeae-maydis) forming rectangular tan-to-gray lesions bounded by leaf veins.",
        suggested_action="Apply strobilurin or triazole foliar fungicide (e.g., azoxystrobin + propiconazole) if disease reaches ear leaf.",
        prevention="Rotate crops with non-hosts (soybean/wheat), manage crop residue, and plant resistant hybrids.",
    ),
    "Corn_(maize)___Common_rust_": DiseaseRecommendation(
        crop="Corn (Maize)",
        condition="Common Rust",
        is_healthy=False,
        severity="Moderate",
        summary="Fungal rust (Puccinia sorghi) characterized by cinnamon-brown pustules scattered across both leaf surfaces.",
        suggested_action="Apply a labeled triazole or strobilurin fungicide if pustules spread rapidly before silking.",
        prevention="Select rust-resistant corn hybrids and stagger planting dates to avoid peak spore pressure.",
    ),
    "Corn_(maize)___Northern_Leaf_Blight": DiseaseRecommendation(
        crop="Corn (Maize)",
        condition="Northern Leaf Blight",
        is_healthy=False,
        severity="High",
        summary="Fungal blight (Exserohilum turcicum) causing long cigar-shaped gray-green to tan necrotic lesions.",
        suggested_action="Apply foliar fungicide (azoxystrobin or pyraclostrobin mix) promptly at early lesion onset.",
        prevention="Use resistant hybrids and practice tillage or 1-2 year non-host crop rotation.",
    ),
    "Corn_(maize)___healthy": DiseaseRecommendation(
        crop="Corn (Maize)",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Foliage is healthy with uniform chlorophyll distribution and no blight or rust pustules.",
        suggested_action="No treatment required. Maintain standard nitrogen management and irrigation.",
        prevention="Scout fields weekly during humid weather and rotate crops annually.",
    ),
    "Grape___Black_rot": DiseaseRecommendation(
        crop="Grape",
        condition="Black Rot",
        is_healthy=False,
        severity="High",
        summary="Fungal infection (Guignardia bidwellii) causing reddish-brown leaf spots with dark borders and black pycnidia.",
        suggested_action="Apply mancozeb, captan, or myclobutanil fungicide and remove mummified berries immediately.",
        prevention="Prune vines for sunlight penetration and clear all overwintering grape mummies.",
    ),
    "Grape___Esca_(Black_Measles)": DiseaseRecommendation(
        crop="Grape",
        condition="Esca (Black Measles)",
        is_healthy=False,
        severity="High",
        summary="Vascular fungal complex causing tiger-stripe interveinal chlorosis/necrosis on grape leaves.",
        suggested_action="Remove severely affected spurs/vines and protect large pruning wounds with wound sealant/fungicide paste.",
        prevention="Prune during dry weather, disinfect shears between vines, and avoid water stress.",
    ),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": DiseaseRecommendation(
        crop="Grape",
        condition="Leaf Blight (Isariopsis Spot)",
        is_healthy=False,
        severity="Moderate",
        summary="Fungal leaf spot producing irregular dark brown lesions that can lead to premature defoliation.",
        suggested_action="Apply copper hydroxide or mancozeb spray and remove heavily infected lower leaves.",
        prevention="Improve trellis airflow and avoid prolonged leaf wetness from overhead sprinklers.",
    ),
    "Grape___healthy": DiseaseRecommendation(
        crop="Grape",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Grapevine leaf shows normal green coloration without necrotic spots or tiger-striping.",
        suggested_action="No intervention needed. Continue regular canopy management.",
        prevention="Maintain balanced pruning, drip irrigation, and periodic scouting.",
    ),
    "Orange___Haunglongbing_(Citrus_greening)": DiseaseRecommendation(
        crop="Orange",
        condition="Huanglongbing (Citrus Greening)",
        is_healthy=False,
        severity="Critical",
        summary="Bacterial disease (Candidatus Liberibacter) transmitted by Asian citrus psyllid causing blotchy leaf mottling.",
        suggested_action="Control Asian citrus psyllid vectors immediately, isolate/remove severely infected trees per local ag guidelines.",
        prevention="Plant certified disease-free nursery stock and monitor traps for psyllids regularly.",
    ),
    "Peach___Bacterial_spot": DiseaseRecommendation(
        crop="Peach",
        condition="Bacterial Spot",
        is_healthy=False,
        severity="Moderate to High",
        summary="Bacterial infection (Xanthomonas arboricola) causing angular water-soaked spots that drop out as shot-holes.",
        suggested_action="Apply fixed copper or oxytetracycline sprays on schedule; avoid high-nitrogen excess.",
        prevention="Plant tolerant peach cultivars and establish windbreaks to reduce sand-blasting injury.",
    ),
    "Peach___healthy": DiseaseRecommendation(
        crop="Peach",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Foliage is healthy with no bacterial shot-hole or leaf curl symptoms.",
        suggested_action="No treatment required. Continue balanced fertilization and irrigation.",
        prevention="Apply dormant copper spray prior to bud swell as seasonal insurance.",
    ),
    "Pepper,_bell___Bacterial_spot": DiseaseRecommendation(
        crop="Bell Pepper",
        condition="Bacterial Spot",
        is_healthy=False,
        severity="High",
        summary="Bacterial disease (Xanthomonas campestris) producing dark water-soaked leaf lesions and yellowing.",
        suggested_action="Spray copper bactericide tank-mixed with mancozeb and remove infected lower leaves.",
        prevention="Use certified disease-free seed, avoid working in wet fields, and rotate away from solanaceous crops.",
    ),
    "Pepper,_bell___healthy": DiseaseRecommendation(
        crop="Bell Pepper",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Pepper leaf is vibrant and free of bacterial lesions or chlorotic halos.",
        suggested_action="No chemical intervention needed. Keep drip irrigation consistent.",
        prevention="Mulch soil to prevent splash dispersal and sanitize garden tools.",
    ),
    "Potato___Early_blight": DiseaseRecommendation(
        crop="Potato",
        condition="Early Blight",
        is_healthy=False,
        severity="Moderate to High",
        summary="Fungal infection (Alternaria solani) causing concentric 'bullseye' dark brown rings surrounded by yellow halos.",
        suggested_action="Apply chlorothalonil, mancozeb, or azoxystrobin fungicide and prune severely blighted lower foliage.",
        prevention="Rotate crops every 2-3 years, maintain adequate nitrogen/potassium, and avoid overhead evening watering.",
    ),
    "Potato___Late_blight": DiseaseRecommendation(
        crop="Potato",
        condition="Late Blight",
        is_healthy=False,
        severity="Critical",
        summary="Oomycete infection (Phytophthora infestans) creating water-soaked dark blotches with pale fungal margins.",
        suggested_action="Apply targeted late-blight fungicide (cymoxanil, dimethomorph, or chlorothalonil) immediately and destroy infected plants.",
        prevention="Use certified disease-free seed tubers, eliminate volunteer potatoes, and hill soil well.",
    ),
    "Potato___healthy": DiseaseRecommendation(
        crop="Potato",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Potato leaf appears healthy with no concentric blight rings or water-soaked necrosis.",
        suggested_action="No treatment required. Continue regular hilling and moisture monitoring.",
        prevention="Scout weekly during cool, wet conditions when blight risk rises.",
    ),
    "Raspberry___healthy": DiseaseRecommendation(
        crop="Raspberry",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Raspberry foliage is clean, green, and free from rust or mosaic mottling.",
        suggested_action="No intervention needed. Maintain trellising and drip irrigation.",
        prevention="Remove spent floricanes after harvest to maximize airflow.",
    ),
    "Soybean___healthy": DiseaseRecommendation(
        crop="Soybean",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Soybean trifoliate foliage appears healthy with uniform green leaf tissue.",
        suggested_action="No treatment required. Continue standard scouting for aphids and foliar fungi.",
        prevention="Rotate with cereal crops and maintain optimal plant spacing.",
    ),
    "Squash___Powdery_mildew": DiseaseRecommendation(
        crop="Squash",
        condition="Powdery Mildew",
        is_healthy=False,
        severity="Moderate",
        summary="Fungal infection (Podosphaera xanthii) forming talcum-like white powdery spots on upper and lower leaves.",
        suggested_action="Apply potassium bicarbonate, neem oil, or sulfur/myclobutanil fungicide promptly.",
        prevention="Plant powdery-mildew-resistant varieties and provide ample spacing for sunlight and airflow.",
    ),
    "Strawberry___Leaf_scorch": DiseaseRecommendation(
        crop="Strawberry",
        condition="Leaf Scorch",
        is_healthy=False,
        severity="Moderate",
        summary="Fungal disease (Diplocarpon earliana) creating irregular dark purple-to-brown blotches that coalesce like scorch.",
        suggested_action="Remove infected older leaves and apply captan or copper-based fungicide.",
        prevention="Renovate beds after harvest, use straw mulch, and switch to drip irrigation.",
    ),
    "Strawberry___healthy": DiseaseRecommendation(
        crop="Strawberry",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Strawberry foliage is crisp and green with no purple scorch lesions.",
        suggested_action="No treatment required. Maintain clean straw mulch around crowns.",
        prevention="Avoid overhead watering and remove dead runners periodically.",
    ),
    "Tomato___Bacterial_spot": DiseaseRecommendation(
        crop="Tomato",
        condition="Bacterial Spot",
        is_healthy=False,
        severity="High",
        summary="Bacterial disease (Xanthomonas spp.) causing small dark greasy spots with yellow halos on leaves.",
        suggested_action="Apply copper hydroxide + mancozeb spray and remove heavily infected lower leaves.",
        prevention="Use hot-water-treated seeds, stake plants for airflow, and avoid handling wet foliage.",
    ),
    "Tomato___Early_blight": DiseaseRecommendation(
        crop="Tomato",
        condition="Early Blight",
        is_healthy=False,
        severity="Moderate to High",
        summary="Fungal infection (Alternaria solani) forming dark target-like concentric rings on older lower leaves.",
        suggested_action="Prune lower affected leaves and apply chlorothalonil, mancozeb, or copper fungicide every 7-10 days.",
        prevention="Mulch base of plants to block soil splash and rotate tomatoes on a 3-year cycle.",
    ),
    "Tomato___Late_blight": DiseaseRecommendation(
        crop="Tomato",
        condition="Late Blight",
        is_healthy=False,
        severity="Critical",
        summary="Aggressive oomycete disease (Phytophthora infestans) producing large dark water-soaked lesions and white mold under leaves.",
        suggested_action="Apply late-blight fungicide (chlorothalonil, mandipropamid, or copper) immediately; bag and discard severely infected plants.",
        prevention="Ensure wide plant spacing, water only at soil level in the morning, and monitor local blight alerts.",
    ),
    "Tomato___Leaf_Mold": DiseaseRecommendation(
        crop="Tomato",
        condition="Leaf Mold",
        is_healthy=False,
        severity="Moderate",
        summary="Fungal disease (Passalora fulva) showing pale yellow spots above and olive-green velvety mold underneath.",
        suggested_action="Ventilate greenhouse/canopy to lower humidity below 85% and apply chlorothalonil or copper fungicide.",
        prevention="Select resistant cultivars and prune lower suckers to increase air movement.",
    ),
    "Tomato___Septoria_leaf_spot": DiseaseRecommendation(
        crop="Tomato",
        condition="Septoria Leaf Spot",
        is_healthy=False,
        severity="Moderate to High",
        summary="Fungal infection (Septoria lycopersici) causing numerous small circular spots with gray centers and dark borders.",
        suggested_action="Remove infected lower leaves and spray chlorothalonil or copper-based fungicide.",
        prevention="Clean up all tomato debris after season, apply mulch, and stake plants off the ground.",
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite": DiseaseRecommendation(
        crop="Tomato",
        condition="Two-Spotted Spider Mite",
        is_healthy=False,
        severity="Moderate",
        summary="Sap-feeding mite infestation causing fine yellow stippling, bronzing, and delicate webbing under leaves.",
        suggested_action="Spray insecticidal soap, horticultural oil, or abamectin miticide thoroughly under leaves.",
        prevention="Reduce plant drought stress, wash dust off foliage, and preserve natural predatory mites.",
    ),
    "Tomato___Target_Spot": DiseaseRecommendation(
        crop="Tomato",
        condition="Target Spot",
        is_healthy=False,
        severity="Moderate",
        summary="Fungal disease (Corynespora cassiicola) forming brown necrotic lesions with subtle concentric rings.",
        suggested_action="Apply azoxystrobin or chlorothalonil fungicide and prune dense lower foliage.",
        prevention="Avoid prolonged leaf wetness and rotate away from solanaceous hosts.",
    ),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": DiseaseRecommendation(
        crop="Tomato",
        condition="Yellow Leaf Curl Virus (TYLCV)",
        is_healthy=False,
        severity="Critical",
        summary="Whitefly-vectored begomovirus causing upward leaf curling, yellowing margins, and stunted growth.",
        suggested_action="Control silverleaf whiteflies with insecticidal soap/neem or yellow sticky traps; rogue severely infected plants.",
        prevention="Use insect-proof netting in nurseries and plant TYLCV-resistant tomato varieties.",
    ),
    "Tomato___Tomato_mosaic_virus": DiseaseRecommendation(
        crop="Tomato",
        condition="Tomato Mosaic Virus (ToMV)",
        is_healthy=False,
        severity="High",
        summary="Stable viral infection producing mottled light/dark green mosaic patterns and fern-like leaf distortion.",
        suggested_action="No chemical cure exists—remove and destroy infected plants and wash hands/tools with milk or 10% bleach.",
        prevention="Use certified virus-free seeds, resistant cultivars, and prohibit tobacco use near seedlings.",
    ),
    "Tomato___healthy": DiseaseRecommendation(
        crop="Tomato",
        condition="Healthy",
        is_healthy=True,
        severity="None",
        summary="Tomato leaf is uniformly green and turgid with no spots, blight lesions, or viral mottling.",
        suggested_action="No treatment required. Continue consistent root-zone watering and balanced fertilization.",
        prevention="Prune lower suckers, apply organic mulch, and inspect weekly.",
    ),
}


def format_class_label(raw_label: str) -> str:
    """Convert raw folder label like 'Tomato___Early_blight' into readable text."""
    rec = RECOMMENDATIONS.get(raw_label)
    if rec:
        return f"{rec.crop} — {rec.condition}"
    parts = raw_label.split("___", 1)
    if len(parts) == 2:
        crop = parts[0].replace("_", " ").replace(",", "").strip()
        cond = parts[1].replace("_", " ").strip()
        return f"{crop} — {cond}"
    return raw_label.replace("_", " ").strip()


def get_recommendation(raw_label: str) -> DiseaseRecommendation:
    """Return structured agronomic recommendation for a predicted class."""
    if raw_label in RECOMMENDATIONS:
        return RECOMMENDATIONS[raw_label]

    parts = raw_label.split("___", 1)
    crop = parts[0].replace("_", " ").strip() if parts else "Plant"
    cond = parts[1].replace("_", " ").strip() if len(parts) > 1 else raw_label.replace("_", " ")
    is_healthy = "healthy" in raw_label.lower()
    if is_healthy:
        return DiseaseRecommendation(
            crop=crop,
            condition="Healthy",
            is_healthy=True,
            severity="None",
            summary="Leaf tissue appears healthy with no significant disease lesions detected.",
            suggested_action="No treatment needed. Continue routine monitoring and proper irrigation.",
            prevention="Maintain balanced nutrition, airflow, and clean tools.",
        )
    return DiseaseRecommendation(
        crop=crop,
        condition=cond,
        is_healthy=False,
        severity="Moderate",
        summary=f"Visual symptoms consistent with {cond} on {crop} foliage.",
        suggested_action=f"Isolate affected foliage and consult an agronomist for targeted {cond} treatment.",
        prevention="Avoid overhead irrigation, sanitize pruning tools, and rotate crops.",
    )
