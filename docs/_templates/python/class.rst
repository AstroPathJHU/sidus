{% if obj.display %}
   {% if is_own_page %}
:class:`~.{{ obj.id }}`
==============={{ "=" * obj.id | length }}
      {% set classname = "." + obj.short_name %}
   {% endif %}
   {% set visible_children = obj.children|selectattr("display")|list %}
   {% set own_page_children = visible_children|selectattr("type", "in", own_page_types)|list %}

.. py:{{ obj.type }}:: {% if is_own_page %}{{ obj.id }}{% else %}{{ obj.short_name }}{% endif %}{% if obj.type_params %}[{{ obj.type_params }}]{% endif %}{% if obj.args %}({{ obj.args }}){% endif %}

   {% for (args, return_annotation) in obj.overloads %}
      {{ " " * (obj.type | length) }}   {{ obj.short_name }}{% if args %}({{ args }}){% endif %}

   {% endfor %}
   {% if obj.bases %}
      {% if "show-inheritance" in autoapi_options %}

   Bases: {% for base in obj.bases %} :class:`~.{{ base }}` {% if not loop.last %}, {% endif %}{% endfor %}
      {% endif %}

      {% if "show-inheritance-diagram" in autoapi_options and obj.bases != ["object"] %}
   .. autoapi-inheritance-diagram:: {{ obj.obj["full_name"] }}
      :parts: 1
         {% if "private-members" in autoapi_options %}
      :private-bases:
         {% endif %}

      {% endif %}
   {% endif %}
   {% if obj.docstring %}

   {{ obj.docstring|indent(3) }}
   {% endif %}

   
   {% set own_page_children_public = own_page_children|selectattr("is_private_member", "equalto", False)|list %}
   {% set own_page_children_private = own_page_children
      | selectattr("is_private_member", "equalto", True)
      | selectattr("inherited", "equalto", False)
      | list %}

   {% macro render_section(type, title, items) %}
        {% if items %}
:class:`~.{{ obj.id }}` {{ title }}
{{ "-" * obj.id | length }}{{ "-" * 30 }}

.. autoapisummary::

            {% for item in items %}
   {{ item.id }}
            {% endfor %}
        {% endif %}
    {% endmacro %}

   {% if is_own_page %}
      {% set visible_attributes = own_page_children_public | selectattr("type", "equalto", "attribute") | list %}
{{ render_section("attribute", "Attributes", visible_attributes) }}
        
      {% set visible_properties = own_page_children_public | selectattr("type", "equalto", "property") | list %}
{{ render_section("property", "Properties", visible_properties) }}

      {% set visible_classes = own_page_children_public | selectattr("type", "equalto", "class") | list %}
{{ render_section("class", "Classes", visible_classes) }}

      {% set visible_methods = own_page_children_public | selectattr("type", "equalto", "method") | list %}
{{ render_section("method", "Methods", visible_methods) }}

      {% set visible_exceptions = own_page_children_public | selectattr("type", "equalto", "exception") | list %}
{{ render_section("exception", "Exceptions", visible_exceptions) }}

      {% macro render_references(type, title, base_items) %}
         {% set visible_base_items = base_items | selectattr("type", "equalto", type) | list %}
         {% if visible_base_items %}

.. toctree::
   :hidden:
   :caption: :class:`~.{{ obj.id }}` {{ title }} References

            {% for item in visible_base_items %}
   {{ item.include_path }}
            {% endfor %}
         {% endif %}
      {% endmacro %}

      {% for type, title in [("attribute", "Attribute"), ("property", "Property"), ("class", "Class"), ("method", "Method"), ("exception", "Exception")] %}
{{ render_references(type, title, own_page_children_public) }}
      {% endfor %}

      {% for type, title in [("attribute", "Private Attribute"), ("property", "Private Property"), ("class", "Private Class"), ("method", "Private Method"), ("exception", "Private Exception")] %}
{{ render_references(type, title, own_page_children_private) }}
      {% endfor %}
   {% endif %}
{% endif %}