"""Public branch A interfaces. Heavy numerical/symbolic dependencies load on demand."""
from wielandt.src.catalogue import candidate_at, catalogue_size, reset_pair, sanz_pair, yu_pair
from wielandt.src.certify_exact import certify, exact_span, modular_screen
from wielandt.src.residuals import residuals
from wielandt.src.search import iter_search
from wielandt.src.verify import verify_certificate
from wielandt.src.verify_record import verify_record

__all__ = ["candidate_at", "catalogue_size", "certify", "exact_span", "iter_search",
           "modular_screen", "reset_pair", "residuals", "sanz_pair", "verify_certificate",
           "verify_record", "yu_pair"]
