"""Lightweight PMML 4.4 XML exporter for linear regression models."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Mapping
from xml.dom import minidom


@dataclass(frozen=True)
class LinearModelExportSpec:
    """Parameters of a fitted linear or affine regression model."""

    model_name: str
    target_name: str
    intercept: float
    coefficients: Dict[str, float]
    version: str = "1.0.0"
    description: str = "Linear regression model exported by bpe"


def _prettify_xml(element: ET.Element) -> str:
    """Serialize an XML ElementTree node with clean indentation."""
    raw = ET.tostring(element, encoding="utf-8")
    parsed = minidom.parseString(raw)
    return parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def export_linear_pmml_lite(spec: LinearModelExportSpec) -> str:
    """Export a fitted linear model as a valid PMML 4.4 XML document."""
    if not spec.coefficients:
        raise ValueError("LinearModelExportSpec.coefficients must not be empty")

    root = ET.Element(
        "PMML",
        {
            "version": "4.4",
            "xmlns": "http://www.dmg.org/PMML-4_4",
        },
    )

    header = ET.SubElement(
        root,
        "Header",
        {
            "copyright": "Business-Prediction-Engine",
            "description": spec.description,
            "modelVersion": spec.version,
        },
    )
    ET.SubElement(header, "Application", {"name": "bpe", "version": spec.version})
    ET.SubElement(header, "Timestamp").text = datetime.now(timezone.utc).isoformat()

    data_dict = ET.SubElement(root, "DataDictionary", {"numberOfFields": str(len(spec.coefficients) + 1)})
    ET.SubElement(
        data_dict,
        "DataField",
        {"name": spec.target_name, "optype": "continuous", "dataType": "double"},
    )
    feature_names = sorted(spec.coefficients)
    for feat in feature_names:
        ET.SubElement(
            data_dict,
            "DataField",
            {"name": feat, "optype": "continuous", "dataType": "double"},
        )

    reg_model = ET.SubElement(
        root,
        "RegressionModel",
        {
            "modelName": spec.model_name,
            "functionName": "regression",
            "algorithmName": "ordinary_least_squares",
        },
    )

    mining_schema = ET.SubElement(reg_model, "MiningSchema")
    ET.SubElement(mining_schema, "MiningField", {"name": spec.target_name, "usageType": "target"})
    for feat in feature_names:
        ET.SubElement(mining_schema, "MiningField", {"name": feat, "usageType": "active"})

    reg_table = ET.SubElement(reg_model, "RegressionTable", {"intercept": f"{spec.intercept:.8g}"})
    for feat in feature_names:
        ET.SubElement(
            reg_table,
            "NumericPredictor",
            {"name": feat, "coefficient": f"{spec.coefficients[feat]:.8g}"},
        )

    return _prettify_xml(root)


def score_from_pmml_lite(xml_text: str, features: Mapping[str, float]) -> float:
    """Parse a PMML-lite XML string and evaluate the linear prediction."""
    root = ET.fromstring(xml_text)
    ns = "{http://www.dmg.org/PMML-4_4}"
    reg_table = root.find(f".//{ns}RegressionTable")
    if reg_table is None:
        raise ValueError("PMML document does not contain a RegressionTable")

    total = float(reg_table.attrib.get("intercept", "0.0"))
    missing: List[str] = []
    for predictor in reg_table.findall(f"{ns}NumericPredictor"):
        name = predictor.attrib["name"]
        coeff = float(predictor.attrib["coefficient"])
        if name not in features:
            missing.append(name)
            continue
        total += coeff * float(features[name])

    if missing:
        raise KeyError(f"Missing required features for PMML scoring: {', '.join(missing)}")
    return total
