{% if obj.display %}
   {% if is_own_page %}
      {% if obj.is_top_level_object %}
:orphan:
      {% endif %}

:py:mod:`~{{ obj.id }}`
============{{ "=" * obj.id|length }}

.. py:module:: {{ obj.name }}

      {% if obj.docstring %}
.. autoapi-nested-parse::

   {{ obj.docstring|indent(3) }}
      {% endif %}
      {% set visible_children = obj.children -%}
      
      {% for type in ["class", "function", "exception"] %}
         {% set items = visible_children | selectattr("type", "equalto", type) | list %}

         {% if items %}
            {% set mod_items = [] %}
            {% set has_original = [] %}
            {%- for item in items -%}
               {% if obj.qual_name in item.obj["original_path"] %}
                  {% set _ = mod_items.append(item) %}
               {% endif %}
               {% if not item.obj["original_path"] %}
                  {% set _ = mod_items.append(item) %}
                  {% set _ = has_original.append(item) %}
               {% endif %}
            {%- endfor %}
            {% if mod_items %}

`{{ obj.short_name }}` {{ type | capitalize }}{% if type == 'class' %}e{% endif %}s
{{ "-" * obj.id|length }}------------
               {% if has_original %}
.. toctree::
   :hidden:

                  {% for item in has_original %}
   /_generated/{{ item.obj["full_name"]  | replace(".", "/") }}
                  {% endfor %}
               {% endif %}

.. autoapisummary::

               {% for item in mod_items %}
                  {% if item.obj["original_path"] %}
   {{ item.obj["original_path"] }}
                  {% else %}
   {{ item.obj["full_name"] }}
                  {% endif %}
               {% endfor %}
            {% endif %}
         {% endif %}
      {% endfor %}

      {% block subpackages %}
      {% set visible_subpackages = obj.subpackages | selectattr("display") | list %}
      {% set visible_submodules = obj.submodules | selectattr("display") | list %}
      {% if visible_subpackages or visible_submodules %}

`{{ obj.short_name }}` Module References
{{ "-" * obj.id|length }}-----------------------

.. toctree::
   :hidden:

         {% for subpackage in visible_subpackages %}
   {{ subpackage.include_path }}
         {% endfor %}
         {% for submodule in visible_submodules %}
   {{ submodule.include_path }}
         {% endfor %}

.. autoapisummary::

         {% for subpackage in visible_subpackages %}
   {{ subpackage.id }}
         {% endfor %}
         {% for submodule in visible_submodules %}
   {{ submodule.id }}
         {% endfor %}

      {% endif %}
      {% endblock %}
   {% endif %}
{% endif %}
