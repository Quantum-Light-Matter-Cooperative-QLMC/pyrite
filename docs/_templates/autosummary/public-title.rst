{# Keep the former fully qualified heading target for incoming links. #}
.. _{{ fullname | lower | replace('.', '-') | replace('_', '-') }}:

{% set campaign_alias = fullname == 'pyrite.campaign.beam_metrics.capture_beam_metrics' %}
{# Keep the former short heading as well when disambiguating search results. #}
{% if module == 'pyrite.tools' or campaign_alias or fullname == 'pyrite.quantum.Channeling' %}
.. _{{ objname | lower | replace('_', '-') }}:

{% endif %}
{% set title = objname %}
{% if fullname == 'pyrite.detectors.timepix_response.get_response' %}
{% set title = 'get_response (Timepix)' %}
{% elif fullname == 'pyrite.detectors.eaglexo_response.get_response' %}
{% set title = 'get_response (Eagle XO)' %}
{% elif fullname == 'pyrite.quantum.Channeling' %}
{% set title = 'Channeling (configuration)' %}
{% elif module == 'pyrite.tools' %}
{% set title = 'tools.' ~ objname %}
{% elif campaign_alias %}
{% set title = 'capture_beam_metrics (campaign)' %}
{% endif %}
{{ title | escape | underline }}

{% if campaign_alias %}
Supported import: ``{{ fullname }}``.
For new code use :py:func:`pyrite.beams.capture_beam_metrics`.
{% else %}
Canonical import: ``{{ fullname }}``.
{% endif %}
